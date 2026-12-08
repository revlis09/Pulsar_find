"""임계값(K 비율) 곡선: LR과 RF의 정밀도·재현율을 K 1%~40%로 비교한다. (Valid 기준)

- 우리 지표는 '점수 상위 K%를 고른다'라서, K%를 바꾸는 것이 임계값을 옮기는 것과 같다.
- LR과 RF를 Train으로만 fit하고, Valid에서 K를 1%씩 바꾸며 계산한다.
- 혼동행렬 그림은 verify/threshold.py(학생 코드)가 만든다.

실행: python threshold_curve.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from metrics import K_RATIO, top_k_scores
from preprocess import load_xy, make_pipeline

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

X_train, y_train = load_xy("data/train.csv")
X_valid, y_valid = load_xy("data/valid.csv")
n = len(X_valid)

models = {
    "logistic_regression": LogisticRegression(random_state=42),
    "random_forest": RandomForestClassifier(random_state=42),
}
scores = {}
for name, model in models.items():
    pipe = make_pipeline(model)
    pipe.fit(X_train, y_train)  # Train으로만 학습
    scores[name] = pipe.predict_proba(X_valid)[:, 1]

# ---------- K 비율을 바꾸며 정밀도·재현율 ----------
rows = []
for name, s in scores.items():
    for pct in range(1, 41):
        k = int(n * pct / 100)
        hits, recall, precision = top_k_scores(s, y_valid, k)
        cutoff = np.sort(s)[::-1][k - 1]  # k번째 후보의 점수 = 이때의 임계값
        rows.append({"model": name, "k_ratio": pct / 100, "k": k, "pulsars_caught": hits,
                     "recall": round(recall, 4), "precision": round(precision, 4),
                     "cutoff_score": round(float(cutoff), 4)})
table = pd.DataFrame(rows)
table.to_csv("threshold_scores.csv", index=False)

# ---------- LR과 RF가 잡은 펄서 수 비교 ----------
wide = table.pivot(index="k_ratio", columns="model", values="pulsars_caught")
wide["lr_minus_rf"] = wide["logistic_regression"] - wide["random_forest"]
print("K 비율별 잡은 펄서 수 (LR − RF)")
print(wide.to_string())

# 재현율이 처음으로 0.95, 0.98, 1.0 이상이 되는 K 비율
for name in scores:
    t = table[table["model"] == name]
    for goal in [0.95, 0.98, 1.0]:
        hit = t[t["recall"] >= goal]
        msg = f"{hit['k_ratio'].iloc[0]:.0%}" if len(hit) else "40%까지 도달 못 함"
        print(f"{name}: 재현율 {goal} 이상이 되는 최소 K = {msg}")

# ---------- 그림: K 비율에 따른 정밀도·재현율 ----------
fig, ax = plt.subplots(figsize=(10, 6))
styles = {"logistic_regression": ("LR", "--"), "random_forest": ("RF", "-")}
for name in scores:
    t = table[table["model"] == name]
    label, ls = styles[name]
    ax.plot(t["k_ratio"] * 100, t["recall"], ls, color="tab:blue", label=f"{label} 재현율")
    ax.plot(t["k_ratio"] * 100, t["precision"], ls, color="tab:orange", label=f"{label} 정밀도")
ax.axvline(K_RATIO * 100, color="gray", ls=":", label="예산 K = 10%")
ax.axvline(y_valid.mean() * 100, color="green", ls=":", alpha=0.6,
           label=f"펄서 비율 {y_valid.mean():.1%}")
ax.set_xlabel("고르는 후보 비율 K (%)")
ax.set_ylabel("점수")
ax.set_ylim(0, 1.02)
ax.set_title("Valid: 고르는 비율(임계값)에 따른 정밀도·재현율")
ax.legend(loc="center right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/threshold_precision_recall.png", dpi=150)
print("\nfigures/threshold_precision_recall.png, threshold_scores.csv 저장 완료")
