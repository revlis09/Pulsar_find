"""채점 함수: 순위표(train_models.py)와 교차 검증(cv.py)이 똑같은 방법으로 채점하게 한 곳에 둔다."""
import numpy as np

K_RATIO = 0.10  # 상위 10%


def top_k_scores(scores, y_true, k):
    """점수가 높은 순서로 k개를 골라 (잡은 펄서 수, Recall@K, Precision@K)를 돌려준다.

    점수가 같은 후보끼리는 원래 행 순서대로 고른다(stable 정렬).
    데이터는 분할 때 이미 섞였기 때문에 행 순서는 사실상 무작위다.
    """
    order = np.argsort(-np.asarray(scores), kind="stable")
    picked = np.asarray(y_true)[order[:k]]
    hits = int(picked.sum())
    return hits, hits / int(np.sum(y_true)), hits / k
