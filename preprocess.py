"""전처리 규칙을 한 곳에 모아 둔 파일.

- 결측값: 0개라서 채우기 단계는 넣지 않았다. (check_data.py에서 확인)
- 이상치: 튀는 값이 펄서일 수 있어서 행을 지우지 않는다. 값의 크기 차이는 스케일링으로 맞춘다.
- 스케일링: StandardScaler (평균 0, 표준편차 1로 맞춤)
  * 이 파일은 Pipeline을 '만들기만' 한다. 기준값(평균·표준편차)은
    모델 학습 때 pipeline.fit(X_train, y_train)을 부를 때 Train에서만 계산된다.
  * Valid/Test에는 fit을 부르지 않고 predict/predict_proba만 쓴다.
"""
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "ip_mean", "ip_std", "ip_kurtosis", "ip_skewness",
    "dm_mean", "dm_std", "dm_kurtosis", "dm_skewness",
]
TARGET = "target"


def load_xy(path):
    """csv 파일을 읽어 특성(X)과 정답(y)으로 나눈다. test.csv에는 쓰지 않는다(최종 판정 때만)."""
    df = pd.read_csv(path)
    return df[FEATURES], df[TARGET]


def make_pipeline(model):
    """스케일링 → 모델 순서로 묶은 Pipeline을 돌려준다. (아직 fit하지 않은 상태)"""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", model),
    ])
