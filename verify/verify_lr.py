# verify_lr.py : 로지스틱 회귀 Recall@10%를 따로 다시 계산
import pandas as pd
from sklearn.linear_model import LogisticRegression
from preprocess import FEATURES, TARGET, make_pipeline

train = pd.read_csv("data/train.csv")
valid = pd.read_csv("data/valid.csv")

pipe = make_pipeline(LogisticRegression(max_iter=1000, random_state=42))
pipe.fit(train[FEATURES], train[TARGET])           # Train에만 fit

score = pipe.predict_proba(valid[FEATURES])[:, 1]  # 펄서일 확률
k = round(len(valid) * 0.10)                       # 상위 10% = 268개
top = valid.assign(score=score).nlargest(k, "score")

n_found = top[TARGET].sum()
n_total = valid[TARGET].sum()
print(f"K={k}, 상위 K개 중 펄서 {n_found}개 / 전체 {n_total}개 = {n_found/n_total:.4f}")