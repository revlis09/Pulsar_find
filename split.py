"""원본 데이터를 Train / Valid / Test (70 / 15 / 15)로 나눠 저장한다.

- 층화 분할: 세 세트의 펄서 비율이 같아지게 나눈다.
  (Recall@K는 세트 안 펄서 수에 따라 달라지므로 비율을 맞춰야 공정하게 비교할 수 있다)
- random_state=42 로 고정해서 누가 실행해도 같은 결과가 나온다.

실행: python split.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = "data/htru2/HTRU_2.csv"

# 원본 CSV에는 열 이름이 없어서 UCI Readme.txt 순서대로 붙인다.
COLUMNS = [
    "ip_mean", "ip_std", "ip_kurtosis", "ip_skewness",  # 통합 프로파일(펄스 모양) 통계값
    "dm_mean", "dm_std", "dm_kurtosis", "dm_skewness",  # DM-SNR 곡선 통계값
    "target",                                           # 0 = 잡음, 1 = 펄서
]

df = pd.read_csv(RAW_PATH, header=None, names=COLUMNS)

# 1) 중복 행 확인 (모든 열 값이 완전히 같은 행)
n_dup = df.duplicated().sum()
print(f"중복 행 수: {n_dup}")

# 2) 먼저 Test 15%를 떼어 낸다.
train_valid, test = train_test_split(
    df, test_size=0.15, stratify=df["target"], random_state=42
)

# 3) 남은 85% 중에서 Valid를 뗀다. 전체의 15%가 되도록 0.15 / 0.85 비율로 자른다.
train, valid = train_test_split(
    train_valid, test_size=0.15 / 0.85, stratify=train_valid["target"], random_state=42
)

# 4) 저장 (test.csv는 저장만 하고, '최종 판정' 전까지 아무도 읽지 않는다)
train.to_csv("data/train.csv", index=False)
valid.to_csv("data/valid.csv", index=False)
test.to_csv("data/test.csv", index=False)

# 5) 세트마다 크기와 펄서 수·비율 출력
print("\n세트    행 수  펄서 수  펄서 비율(%)")
for name, part in [("train", train), ("valid", valid), ("test", test)]:
    n_pos = int(part["target"].sum())
    print(f"{name:<6} {len(part):>6} {n_pos:>7} {n_pos / len(part) * 100:>11.2f}")
