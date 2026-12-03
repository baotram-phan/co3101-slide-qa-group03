from math import log2


def ndcg_at_k(ranked_ids, relevant_ids, k=5):
    ranked, relevant = _validate(ranked_ids, relevant_ids, k)
    dcg = sum(1 / log2(i + 2) for i, pid in enumerate(ranked) if pid in relevant)
    ideal = sum(1 / log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / ideal


def recall_at_k(ranked_ids, relevant_ids, k=5):
    ranked, relevant = _validate(ranked_ids, relevant_ids, k)
    return len(set(ranked) & relevant) / len(relevant)


def _validate(ranked_ids, relevant_ids, k):
    if k < 1:
        raise ValueError("k phải lớn hơn 0.")
    ranked, relevant = list(ranked_ids)[:k], set(relevant_ids)
    if not relevant or len(set(ranked)) != len(ranked):
        raise ValueError("Cần nhãn trang đúng và top k không được lặp trang.")
    return ranked, relevant
