"""탐색 그래프 2개를 그린다. Train 데이터만 사용한다. (Valid·Test는 보지 않는다)

그래프 1: 열 8개의 분포를 잡음(0)과 펄서(1)로 나눠 상자 그림으로 비교 → 어느 열이 둘을 잘 가르는지
그래프 2: 열끼리의 상관계수 히트맵 → 비슷한 정보를 가진 열이 있는지

실행: python eda.py
"""
import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
import pandas as pd

from preprocess import FEATURES, TARGET

plt.rcParams["font.family"] = "AppleGothic"   # 한글 글꼴 (macOS)
plt.rcParams["axes.unicode_minus"] = False

train = pd.read_csv("data/train.csv")

# ---------- 그래프 1: 열별 상자 그림 (잡음 vs 펄서) ----------
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, col in zip(axes.flat, FEATURES):
    noise = train.loc[train[TARGET] == 0, col]
    pulsar = train.loc[train[TARGET] == 1, col]
    ax.boxplot([noise, pulsar], tick_labels=["잡음(0)", "펄서(1)"], showfliers=False)
    ax.set_title(col)
fig.suptitle("Train: 열별 분포 비교 (상자 그림, 극단값 점은 숨김)")
fig.tight_layout()
fig.savefig("figures/eda1_boxplot_by_class.png", dpi=150)

# ---------- 그래프 2: 상관계수 히트맵 ----------
corr = train[FEATURES + [TARGET]].corr()
fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax)
ax.set_title("Train: 열끼리 상관계수")
fig.tight_layout()
fig.savefig("figures/eda2_correlation.png", dpi=150)

# ---------- 숫자로도 확인: 정답(target)과의 상관계수 크기 순위 ----------
print("정답(target)과의 상관계수 (절댓값 큰 순)")
print(corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).round(3).to_string())
