# cv_check.py : 조각별 Recall@10%를 직접 계산해 LR과 RF를 비교
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from preprocess import FEATURES, TARGET, make_pipeline

train = pd.read_csv("data/train.csv")
X, y = train[FEATURES], train[TARGET]

models = {
    "LR": LogisticRegression(max_iter=1000, random_state=42),
    "RF": RandomForestClassifier(random_state=42),
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for i, (tr, va) in enumerate(skf.split(X, y), start=1):
    k = round(len(va) * 0.10)                      # 이 조각의 상위 10%
    line = f"조각 {i} (K={k}): "
    for name, model in models.items():
        pipe = make_pipeline(model)
        pipe.fit(X.iloc[tr], y.iloc[tr])           # 학습용 4조각에만 fit
        score = pipe.predict_proba(X.iloc[va])[:, 1]
        top = y.iloc[va].to_frame().assign(s=score).nlargest(k, "s")
        found = top[TARGET].sum()
        line += f"{name} {found}/{y.iloc[va].sum()} = {found / y.iloc[va].sum():.4f}   "
    print(line)