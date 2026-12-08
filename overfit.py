"""과적합 실험: 결정나무의 max_depth를 1~20으로 바꾸며 Train과 Valid의 Recall@10%를 비교한다.

- 깊이마다 Train으로만 fit한다.
- Train 점수: 학습에 쓴 Train을 그대로 채점 (K = Train의 10%)
- Valid 점수: 학습에 안 쓴 Valid를 채점 (K = Valid의 10% = 268)
- 점선: 깊이 제한 없음(3차시 순위표의 결정나무, 0.8618)

실행: python overfit.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from metrics import K_RATIO, top_k_scores
from preprocess import load_xy, make_pipeline

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

X_train, y_train = load_xy("data/train.csv")
X_valid, y_valid = load_xy("data/valid.csv")
k_train = int(len(X_train) * K_RATIO)
k_valid = int(len(X_valid) * K_RATIO)


def recall_at_10(pipe, X, y, k):
    scores = pipe.predict_proba(X)[:, 1]
    _, recall, _ = top_k_scores(scores, y, k)
    return recall, len(np.unique(scores))


rows = []
for depth in [*range(1, 21), None]:
    pipe = make_pipeline(DecisionTreeClassifier(max_depth=depth, random_state=42))
    pipe.fit(X_train, y_train)  # Train으로만 학습
    tr, _ = recall_at_10(pipe, X_train, y_train, k_train)
    va, n_unique = recall_at_10(pipe, X_valid, y_valid, k_valid)
    rows.append({
        "max_depth": "None" if depth is None else depth,
        "train_recall_at_10pct": round(tr, 4),
        "valid_recall_at_10pct": round(va, 4),
        "gap": round(tr - va, 4),
        "valid_unique_scores": n_unique,  # Valid에서 나온 서로 다른 점수 개수
    })

df = pd.DataFrame(rows)
df.to_csv("overfit_scores.csv", index=False)
print(df.to_string(index=False))

# ---------- 그래프 ----------
curve = df[df["max_depth"] != "None"]
no_limit = df[df["max_depth"] == "None"].iloc[0]
best = curve.loc[curve["valid_recall_at_10pct"].idxmax()]

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(curve["max_depth"], curve["train_recall_at_10pct"], "o-", label="Train")
ax.plot(curve["max_depth"], curve["valid_recall_at_10pct"], "s-", label="Valid")
ax.axhline(no_limit["valid_recall_at_10pct"], ls="--", color="gray",
           label=f"Valid, 깊이 제한 없음 ({no_limit['valid_recall_at_10pct']:.3f})")
ax.annotate(f"Valid 최고: 깊이 {best['max_depth']} ({best['valid_recall_at_10pct']:.3f})",
            xy=(best["max_depth"], best["valid_recall_at_10pct"]),
            xytext=(best["max_depth"] + 2, best["valid_recall_at_10pct"] - 0.06),
            arrowprops={"arrowstyle": "->"})
ax.set_xticks(range(1, 21))
ax.set_xlabel("결정나무 max_depth")
ax.set_ylabel("Recall@10%")
ax.set_title("과적합 실험: 결정나무 깊이에 따른 Train·Valid Recall@10%")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/overfit.png", dpi=150)
print("\nfigures/overfit.png, overfit_scores.csv 저장 완료")
