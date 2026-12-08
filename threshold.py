import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay
from preprocess import FEATURES, TARGET, make_pipeline

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

train = pd.read_csv("data/train.csv")
valid = pd.read_csv("data/valid.csv")

pipe = make_pipeline(RandomForestClassifier(random_state=42))
pipe.fit(train[FEATURES], train[TARGET])            # Train에만 fit
score = pipe.predict_proba(valid[FEATURES])[:, 1]

v = valid.assign(score=score).sort_values("score", ascending=False)
n_pos = v[TARGET].sum()

print("비율    K   펄서  정밀도  재현율  경계점수")
for pct in [5, 7.5, 10, 12.5, 15, 20, 25, 30]:
    k = int(len(v) * pct / 100)
    found = v[TARGET].iloc[:k].sum()
    print(f"{pct:>4}% {k:>4} {found:>5}  {found/k:.3f}   {found/n_pos:.3f}   {v['score'].iloc[k-1]:.3f}")

# 10%일 때 혼동행렬 그림
k = int(len(v) * 0.10)
v["pick"] = 0
v.iloc[:k, v.columns.get_loc("pick")] = 1
ConfusionMatrixDisplay.from_predictions(
    v[TARGET], v["pick"], display_labels=["잡음(0)", "펄서(1)"], cmap="Blues")
plt.title("Valid 혼동행렬 (RF, 상위 10% 선택)")
plt.xlabel("모델 판단 (1 = 상위 10%로 고름)")
plt.ylabel("실제")
plt.tight_layout()
plt.savefig("figures/confusion_matrix_valid.png", dpi=150)
print("\n그림 저장: figures/confusion_matrix_valid.png")