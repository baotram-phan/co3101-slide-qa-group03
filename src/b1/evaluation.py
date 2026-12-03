import time
from dataclasses import asdict
from statistics import mean, median

from .metrics import ndcg_at_k, recall_at_k
from .pipeline import sync


def evaluate(retriever, queries, qrels, dataset, method, device="cpu", warmups=1):
    if not queries or set(queries) != set(qrels):
        raise ValueError("Câu hỏi và nhãn phải có cùng tập mã không rỗng.")
    candidates = set(retriever.page_ids)
    if any(not gold or not set(gold).issubset(candidates) for gold in qrels.values()):
        raise ValueError("Nhãn tham chiếu trang không có trong tập ứng viên.")
    if warmups < 0:
        raise ValueError("Số lượt khởi động phải không âm.")
    first_query = next(iter(queries.values()))
    for _ in range(warmups):
        retriever.search(first_query, k=5)
    sync(device)
    rows, latencies = [], []
    for qid, query in queries.items():
        sync(device)
        started = time.perf_counter()
        hits = retriever.search(query, k=5)
        sync(device)
        latencies.append(time.perf_counter() - started)
        ranked, gold = [hit.page_id for hit in hits], sorted(qrels[qid])
        rows.append({"question_id": qid, "query": query, "relevant_pages": gold,
                     "top5": ranked, "hits": [asdict(hit) for hit in hits],
                     "ndcg_at_5": ndcg_at_k(ranked, gold),
                     "recall_at_5": recall_at_k(ranked, gold)})
    times = sorted(latencies)
    import math
    summary = {"dataset": dataset, "method": method, "pages": len(candidates),
               "questions": len(rows), "ndcg_at_5": mean(r["ndcg_at_5"] for r in rows),
               "recall_at_5": mean(r["recall_at_5"] for r in rows)}
    return {"summary": summary, "per_query": rows,
            "timing": {"unit": "seconds", "warmup_queries": warmups,
                       "query_mean": mean(times), "query_median": median(times),
                       "query_p95": times[math.ceil(.95 * len(times)) - 1],
                       "per_query": latencies}}


def compare_runs(runs):
    if not runs:
        raise ValueError("Cần ít nhất một file kết quả.")
    reference = None
    table = []
    for run in runs:
        rows = run["per_query"]
        signature = {r["question_id"]: (r["query"], tuple(sorted(r["relevant_pages"]))) for r in rows}
        if len(signature) != len(rows) or not rows:
            raise ValueError("File kết quả có mã câu trùng hoặc rỗng.")
        summary = run["summary"]
        identity = (summary["dataset"], summary["pages"], signature)
        if reference is None:
            reference = identity
        elif identity != reference:
            raise ValueError("Chỉ so sánh các lần chạy cùng bộ dữ liệu, câu hỏi, nhãn và số trang.")
        recomputed = {"ndcg_at_5": mean(ndcg_at_k(r["top5"], r["relevant_pages"]) for r in rows),
                      "recall_at_5": mean(recall_at_k(r["top5"], r["relevant_pages"]) for r in rows)}
        for key, value in recomputed.items():
            if abs(value - summary[key]) > 0.0001:
                raise ValueError(f"Điểm tổng hợp {key} không khớp kết quả từng câu.")
        table.append({"method": summary["method"], **recomputed,
                      "correct_top5": sum(bool(set(r["top5"]) & set(r["relevant_pages"])) for r in rows),
                      "questions": len(rows)})
    return table
