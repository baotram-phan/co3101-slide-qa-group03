"""Binary page-level retrieval metrics from the group's W3 notebook."""

from itertools import islice
from math import log2


def _prepare(ranked_pages, relevant_pages, k):
    if k < 1:
        raise ValueError("k phải lớn hơn 0.")
    relevant = set(relevant_pages)
    if not relevant:
        raise ValueError("Cần có danh sách trang đáp án đúng.")
    ranked = list(islice(ranked_pages, k))
    if len(ranked) != len(set(ranked)):
        raise ValueError("Danh sách kết quả có trang bị lặp.")
    return ranked, relevant


def recall_at_k(ranked_pages, relevant_pages, k=5):
    ranked, relevant = _prepare(ranked_pages, relevant_pages, k)
    return len(set(ranked) & relevant) / len(relevant)


def ndcg_at_k(ranked_pages, relevant_pages, k=5):
    ranked, relevant = _prepare(ranked_pages, relevant_pages, k)
    dcg = sum(1 / log2(rank + 1) for rank, page in enumerate(ranked, start=1) if page in relevant)
    idcg = sum(1 / log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return dcg / idcg
