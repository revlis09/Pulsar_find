"""기준선 2개 + 모델 4개를 같은 Valid로 채점해 scoreboard.csv에 기록한다.

채점 방법 (Recall@10%)
- 각 방법이 Valid 후보마다 '펄서일 것 같은 점수'를 낸다.
- 점수가 높은 순서로 상위 10% (K = 2,685 × 0.10 = 268개)를 고른다.
- Recall@10% = 고른 268개 안의 진짜 펄서 수 ÷ Valid 전체 펄서 수(246)

규칙
- fit에는 Train만 넣는다. Valid는 점수를 내는 데만 쓴다. test.csv는 읽지 않는다.
- random_state=42, 모델은 기본 설정 그대로 쓴다.

실행: python train_models.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from metrics import K_RATIO, top_k_scores
from preprocess import load_xy, make_pipeline

X_train, y_train = load_xy("data/train.csv")
X_valid, y_valid = load_xy("data/valid.csv")

K = int(len(X_valid) * K_RATIO)  # 2,685 × 0.10 = 268.5 → 268개 (소수점 버림)
N_PULSAR = int(y_valid.sum())


results = []


def record(name, scores):
    hits, recall, precision = top_k_scores(scores, y_valid, K)
    n_unique = len(np.unique(scores))  # 서로 다른 점수 개수 (적으면 동점이 많다는 뜻)
    results.append({
        "model": name,
        "recall_at_10pct": round(recall, 4),
        "precision_at_10pct": round(precision, 4),
        "pulsars_caught": hits,
        "k": K,
        "valid_pulsars": N_PULSAR,
        "unique_scores": n_unique,
    })
    print(f"{name:<22} Recall@10% = {recall:.4f}  (잡은 펄서 {hits}/{N_PULSAR})")


# ---------- 기준선 1: 아무것도 안 함 (무작위로 10% 고르기) ----------
rng = np.random.default_rng(42)
record("baseline_random", rng.random(len(X_valid)))

# ---------- 기준선 2: 사람 규칙 (ip_kurtosis가 큰 순서) ----------
# 학습이 없는 규칙이라 Train을 쓰지 않고, Valid의 ip_kurtosis 값을 그대로 점수로 쓴다.
record("baseline_rule_ip_kurtosis", X_valid["ip_kurtosis"].to_numpy())

# ---------- 모델 4개: 모두 스케일링 → 모델 Pipeline, Train으로만 fit ----------
models = {
    "logistic_regression": LogisticRegression(random_state=42),
    "decision_tree": DecisionTreeClassifier(random_state=42),
    "random_forest": RandomForestClassifier(random_state=42),
    "knn": KNeighborsClassifier(),
}
for name, model in models.items():
    pipe = make_pipeline(model)
    pipe.fit(X_train, y_train)                      # 기준값·학습은 Train에서만
    scores = pipe.predict_proba(X_valid)[:, 1]      # Valid는 점수만 낸다
    record(name, scores)

# ---------- 순위표 저장 ----------
board = pd.DataFrame(results).sort_values("recall_at_10pct", ascending=False)
board.insert(0, "rank", range(1, len(board) + 1))
board.to_csv("scoreboard.csv", index=False)
print("\nscoreboard.csv 저장 완료")
print(board.to_string(index=False))
