"""HTRU2 데이터의 기본 정보만 확인하는 코드 (분할·학습은 하지 않는다)

실행: python check_data.py data/htru2/HTRU_2.csv
"""
import sys

import pandas as pd

# 원본 CSV에는 열 이름이 없다. UCI Readme.txt 설명 순서대로 이름을 붙인다.
# 앞 4개: 통합 프로파일(펄스 모양)의 통계값, 뒤 4개: DM-SNR 곡선의 통계값
COLUMNS = [
    "ip_mean",      # 1. 통합 프로파일 평균
    "ip_std",       # 2. 통합 프로파일 표준편차
    "ip_kurtosis",  # 3. 통합 프로파일 초과 첨도
    "ip_skewness",  # 4. 통합 프로파일 왜도
    "dm_mean",      # 5. DM-SNR 곡선 평균
    "dm_std",       # 6. DM-SNR 곡선 표준편차
    "dm_kurtosis",  # 7. DM-SNR 곡선 초과 첨도
    "dm_skewness",  # 8. DM-SNR 곡선 왜도
    "target",       # 정답: 0 = 잡음, 1 = 진짜 펄서
]

path = sys.argv[1] if len(sys.argv) > 1 else "data/htru2/HTRU_2.csv"
df = pd.read_csv(path, header=None, names=COLUMNS)

print("1) 행 수, 열 수:", df.shape)

print("\n2) 열 이름과 자료형")
print(df.dtypes.to_string())

print("\n3) 정답 열 0/1 개수와 비율")
counts = df["target"].value_counts().sort_index()
ratios = df["target"].value_counts(normalize=True).sort_index()
print(pd.DataFrame({"개수": counts, "비율(%)": (ratios * 100).round(2)}).to_string())

print("\n4) 열마다 결측값 개수")
print(df.isna().sum().to_string())
