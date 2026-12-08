import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from preprocess import FEATURES, TARGET, make_pipeline

train = pd.read_csv("data/train.csv")
valid = pd.read_csv("data/valid.csv")

pipe = make_pipeline(RandomForestClassifier(random_state=42))
pipe.fit(train[FEATURES], train[TARGET])            # Train에만 fit

score = pipe.predict_proba(valid[FEATURES])[:, 1]
k = int(len(valid) * 0.10)                          # 상위 10% (AI 코드와 같은 int 방식)

# 상위 K개를 '펄서'로 고른 것으로 보고 혼동행렬 만들기
v = valid.assign(score=score).sort_values("score", ascending=False)
v["pick"] = 0
v.iloc[:k, v.columns.get_loc("pick")] = 1

found = v["pick"][v[TARGET] == 1].sum()
n_pos = v[TARGET].sum()
print(f"K={k}, 상위 K개 중 펄서 {found}개 / 전체 {n_pos}개, Recall@10% = {found/n_pos:.4f}")
print(f"무작위 대비 {found / (n_pos * 0.10):.1f}배")   # 무작위면 펄서의 10%만 잡힘
print(f"경계 점수(K번째 후보의 점수) = {v['score'].iloc[k-1]:.3f}")

print("\n혼동행렬 [행: 실제 잡음/펄서, 열: 안 고름/고름]")
print(confusion_matrix(v[TARGET], v["pick"]))

print("\n열 중요도 (큰 순)")
imp = pd.Series(pipe.named_steps["model"].feature_importances_, index=FEATURES)
print(imp.sort_values(ascending=False).round(3).to_string())

# 놓친 펄서 (보고서 5장 '틀린 사례'용)
missed = v[(v[TARGET] == 1) & (v["pick"] == 0)]
print(f"\n놓친 펄서 {len(missed)}개 중 점수 높은 순 5개")
print(missed[FEATURES + ["score"]].head().round(2).to_string())