"""Train 안에서 5겹 교차 검증으로 Recall@10%가 얼마나 흔들리는지 본다.

- Train만 쓴다. (Valid·Test는 읽지 않는다)
- StratifiedKFold: 다섯 조각 모두 펄서 비율이 같게 나눈다. random_state=42
- 조각마다: 나머지 4조각으로 fit → 남은 1조각에서 점수 상위 10%를 골라 Recall@10%
- 결과: 모델마다 5번 점수, 평균, 표준편차 → cv_scores.csv

실행: python cv.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from metrics import K_RATIO, top_k_scores  # 채점 방법은 순위표와 똑같이 쓴다
from preprocess import load_xy, make_pipeline

X, y = load_xy("data/train.csv")

models = {
    "logistic_regression": LogisticRegression(random_state=42),
    "decision_tree": DecisionTreeClassifier(random_state=42),
    "random_forest": RandomForestClassifier(random_state=42),
    "knn": KNeighborsClassifier(),
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = {name: [] for name in ["baseline_rule_ip_kurtosis", *models]}

for fold, (fit_idx, eval_idx) in enumerate(skf.split(X, y), start=1):
    X_fit, y_fit = X.iloc[fit_idx], y.iloc[fit_idx]
    X_eval, y_eval = X.iloc[eval_idx], y.iloc[eval_idx]
    k = int(len(X_eval) * K_RATIO)
    print(f"[조각 {fold}] 채점 후보 {len(X_eval)}개, 펄서 {int(y_eval.sum())}개, K={k}")

    # 사람 규칙: 학습 없이 ip_kurtosis 값 그대로
    _, recall, _ = top_k_scores(X_eval["ip_kurtosis"].to_numpy(), y_eval, k)
    rows["baseline_rule_ip_kurtosis"].append(recall)

    for name, model in models.items():
        pipe = make_pipeline(model)
        pipe.fit(X_fit, y_fit)  # 기준값·학습은 4조각에서만
        _, recall, _ = top_k_scores(pipe.predict_proba(X_eval)[:, 1], y_eval, k)
        rows[name].append(recall)

table = pd.DataFrame(rows, index=[f"fold{i}" for i in range(1, 6)]).T
table["mean"] = table.mean(axis=1)
table["std"] = table[[f"fold{i}" for i in range(1, 6)]].std(axis=1)
table = table.sort_values("mean", ascending=False).round(4)
table.index.name = "model"
table.to_csv("cv_scores.csv")
print("\ncv_scores.csv 저장 완료 (평균 높은 순)")
print(table.to_string())
