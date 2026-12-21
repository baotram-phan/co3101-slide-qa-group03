"""Read-only catalog of the group's saved experiments."""

import re

from .common import read_json
from .evaluation import compare_runs

METHOD_NAMES = {"bm25": "OCR + BM25", "e5": "OCR + E5", "colsmol": "colSmol-500M"}
DATASETS = {
    "w5": {"key": "w5", "week": "W5", "name": "Slide tiếng Việt", "dataset": "FSKN 09",
           "questions": 120, "pages": 41, "language": "Tiếng Việt",
           "description": "120 câu hỏi trên 41 trang, đánh số theo PDF và tính cả trang bìa."},
    "w4": {"key": "w4", "week": "W4", "name": "DocVQA", "dataset": "ViDoRe · DocVQA",
           "questions": 500, "pages": 500, "language": "Tiếng Anh",
           "description": "vidore/docvqa_test_subsampled · split test. Chấm điểm bằng mã đánh giá của nhóm."},
}
LOCAL_RUNS = {
    "bm25": "w5_bm25_check1.json",
    "e5": "w5_e5_colab_ocr_check1.json",
    "colsmol": "colsmol_vietnamese_results.json",
}
DOCVQA_RUNS = {
    "bm25": "bm25_docvqa_results.json",
    "e5": "e5_docvqa_results.json",
    "colsmol": "colsmol_docvqa_results.json",
}


def _docvqa_runs(repository):
    runs = {}
    queries = {}
    for method, filename in DOCVQA_RUNS.items():
        path = repository / "outputs" / filename
        if not path.is_file():
            continue
        run = read_json(path)
        summary = run["summary"]
        rows = run["per_query"]
        if (summary["dataset"] != "vidore/docvqa_test_subsampled"
                or summary["pages"] != 500 or summary["questions"] != 500 or len(rows) != 500
                or summary.get("split", "test") != "test"):
            raise ValueError(f"Tệp {filename} không khớp tập DocVQA test 500 câu / 500 trang.")
        for row in rows:
            if len(row["top5"]) != 5 or len(set(row["top5"])) != 5:
                raise ValueError(f"Tệp {filename} có top 5 không hợp lệ cho {row['question_id']}.")
            if row.get("query"):
                qid = row["question_id"]
                if qid in queries and queries[qid] != row["query"]:
                    raise ValueError(f"Nội dung câu hỏi {qid} khác nhau giữa các tệp DocVQA.")
                queries[qid] = row["query"]
        runs[method] = run

    # The W4 colSmol export omits query text. Join by ID in memory and let
    # compare_runs verify matching labels and metrics across the exports.
    normalized = {}
    for method, run in runs.items():
        rows = []
        for row in run["per_query"]:
            query = row.get("query") or queries.get(row["question_id"])
            if not query:
                raise ValueError(f"Thiếu nội dung câu hỏi {row['question_id']}. Bổ sung JSON BM25 hoặc E5.")
            rows.append({**row, "query": query})
        normalized[method] = {**run, "per_query": rows}
    if normalized:
        compare_runs(list(normalized.values()))
    return normalized


def _docvqa_official_runs(repository):
    saved_runs = _docvqa_runs(repository)
    if not saved_runs:
        return {}
    references = read_json(repository / "examples" / "reference_results.json")
    reference_key = next(name for name in references if name.startswith("VIDORE_OFFICIAL"))
    official_summaries = dict(zip(METHOD_NAMES, references[reference_key], strict=True))

    first_run = next(iter(saved_runs.values()))
    grouped = {}
    for row in first_run["per_query"]:
        query = row["query"]
        if query not in grouped:
            grouped[query] = {
                "question_id": row["question_id"],
                "query": query,
                "merged_question_ids": [],
                "relevant_pages": set(),
            }
        grouped[query]["merged_question_ids"].append(row["question_id"])
        grouped[query]["relevant_pages"].update(row["relevant_pages"])

    runs = {}
    for method in METHOD_NAMES:
        if method not in saved_runs:
            continue
        first_by_query = {}
        for row in saved_runs[method]["per_query"]:
            if row["query"] not in first_by_query:
                first_by_query[row["query"]] = row
        merged_rows = []
        for query, meta in grouped.items():
            source_row = first_by_query[query]
            entry = {
                "question_id": meta["question_id"],
                "query": query,
                "merged_question_ids": list(meta["merged_question_ids"]),
                "relevant_pages": sorted(meta["relevant_pages"]),
                "top5": list(source_row["top5"]),
            }
            if "hits" in source_row:
                entry["hits"] = list(source_row["hits"])
            merged_rows.append(entry)
        official_score = official_summaries[method]
        correct = sum(bool(set(row["top5"]) & set(row["relevant_pages"])) for row in merged_rows)
        runs[method] = {
            "summary": {
                **official_score,
                "method": method,
                "pages": 500,
                "questions": 451,
                "correct_top5": correct,
            },
            "per_query": merged_rows,
        }
    return runs


def catalog(repository):
    items = []
    for key, definition in DATASETS.items():
        item = dict(definition)
        if key == "w4":
            item["snapshots"] = [
                {"key": "reference", "name": "Bộ chấm nội bộ (500 câu)"},
                {"key": "official", "name": "ViDoRe v5 chính thức (451 query)"},
            ]
        else:
            item["snapshots"] = [{"key": "reference", "name": "Tổng kết đã xác nhận"}]
            if any((repository / "outputs" / name).is_file() for name in LOCAL_RUNS.values()):
                item["snapshots"].append({"key": "local", "name": "Chạy lại trong repo"})
        items.append(item)
    return items


def _runs(repository, key, snapshot):
    if key not in DATASETS:
        raise ValueError("Bộ thực nghiệm không tồn tại.")
    valid_snapshots = {"reference", "official"} if key == "w4" else {"reference", "local"}
    if snapshot not in valid_snapshots:
        raise ValueError("Lượt thực nghiệm không tồn tại.")
    if snapshot == "local":
        runs = {}
        for method, name in LOCAL_RUNS.items():
            path = repository / "outputs" / name
            if path.is_file():
                run = read_json(path)
                compare_runs([run])
                if run["summary"]["pages"] != 41 or run["summary"]["questions"] != 120:
                    raise ValueError(f"Tệp {name} không khớp tập FSKN 09.")
                runs[method] = run
        if not runs:
            raise ValueError("Chưa có tệp chạy lại trong repo.")
        compare_runs(list(runs.values()))
        return runs

    if key == "w4" and snapshot == "reference":
        saved_runs = _docvqa_runs(repository)
        if saved_runs:
            return saved_runs
    if key == "w4" and snapshot == "official":
        official_runs = _docvqa_official_runs(repository)
        if official_runs:
            return official_runs

    references = read_json(repository / "examples" / "reference_results.json")
    prefix = "VIDORE_OFFICIAL" if (key == "w4" and snapshot == "official") else key.upper()
    reference_key = next(name for name in references if name.startswith(prefix))
    runs = {}
    example = read_json(repository / "examples" / "q010.json") if key == "w5" else None
    for method, summary in zip(METHOD_NAMES, references[reference_key], strict=True):
        rows = []
        if example:
            rows.append({
                "question_id": example["question_id"], "query": example["query"],
                "relevant_pages": example["relevant_pages"], "top5": example["rankings"][method],
            })
        runs[method] = {"summary": summary, "per_query": rows}
    return runs


def experiment(repository, key, snapshot):
    runs = _runs(repository, key, snapshot)
    references = read_json(repository / "examples" / "reference_results.json")
    info = dict(DATASETS[key])
    info["snapshot"] = snapshot
    info["system_cost"] = references.get("T4_SYSTEM_COST · FSKN 09 · Tesla T4") if key == "w5" else None
    if key == "w4" and snapshot == "official":
        info["questions"] = 451
        info["description"] = (
            "vidore/docvqa_test_subsampled · split test · Evaluator ViDoReEvaluatorQA v5.0.0 chính thức "
            "(gộp 500 dòng thành 451 chuỗi truy vấn phân biệt)."
        )
        info["source"] = (
            "Kết quả chạy thực tế bằng gói vidore-benchmark==5.0.0 trên Colab Tesla T4 "
            "(dataset revision 49bf8f13e13c41dd8cdb0cae5314e31c1da1e0d6). "
            "Đối chiếu từng truy vấn gộp từ JSON kết quả DocVQA của nhóm."
            if any(run["per_query"] for run in runs.values()) else
            "Kết quả chạy thực tế bằng gói vidore-benchmark==5.0.0 trên Colab Tesla T4 "
            "(dataset revision 49bf8f13e13c41dd8cdb0cae5314e31c1da1e0d6)."
        )
    elif key == "w4":
        info["source"] = (
            "JSON kết quả DocVQA của nhóm. Câu hỏi được đối chiếu theo mã câu và nhãn trang giữa các phương pháp. "
            "Điểm được tính bằng mã đánh giá của nhóm."
            if any(run["per_query"] for run in runs.values()) else
            "Tổng hợp nhóm đã xác nhận. Chưa có JSON từng câu DocVQA trong danh mục."
        )
    elif snapshot == "reference":
        info["source"] = (
            "Đo đồng bộ trên cùng Runtime Colab Tesla T4 (41 trang, 120 câu tiếng Việt). "
            "Gán nhãn độc lập 2 người: đồng thuận 120/120 (Cohen's Kappa = 1.0000). Chi tiết mẫu Q010 lấy từ notebook."
        )
    else:
        info["source"] = (
            "Kết quả từ outputs/. BM25 dùng OCR chạy lại, E5 dùng OCR Colab đã lưu. "
            "colSmol lấy từ JSON kết quả slide tiếng Việt đã lưu."
        )
    info["summaries"] = []
    for method, run in runs.items():
        score = run["summary"]
        correct = score.get("correct_top5")
        if correct is None and run["per_query"]:
            correct = sum(bool(set(row["top5"]) & set(row["relevant_pages"])) for row in run["per_query"])
        info["summaries"].append({
            "method": method, "name": METHOD_NAMES[method],
            "ndcg_at_5": score["ndcg_at_5"], "recall_at_5": score["recall_at_5"],
            "correct_top5": correct,
        })
    first_run = next(iter(runs.values()))
    info["question_ids"] = [row["question_id"] for row in first_run["per_query"]]
    return info

def _preview_url(repository, key, page_id):
    if key == "w5" and (repository / "data" / "slides.pdf").is_file():
        return f"/web/experiments/{key}/pages/{page_id}"
    if key == "w4" and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", page_id):
        if (repository / "data" / "docvqa_images" / f"{page_id}.png").is_file():
            return f"/web/experiments/{key}/pages/{page_id}"
    return None


def question(repository, key, snapshot, qid):
    runs = _runs(repository, key, snapshot)
    records = []
    reference = None
    for method, run in runs.items():
        row = next((row for row in run["per_query"] if row["question_id"] == qid), None)
        if row is None:
            continue
        reference = row
        scores = {hit["page_id"]: hit["score"] for hit in row.get("hits", [])}
        records.append({
            "method": method, "name": METHOD_NAMES[method],
            "correct_ranks": [rank for rank, page in enumerate(row["top5"], 1) if page in row["relevant_pages"]],
            "hits": [{
                "page_id": page, "rank": rank, "relevant": page in row["relevant_pages"],
                "score": scores.get(page),
                "image_url": _preview_url(repository, key, page),
            } for rank, page in enumerate(row["top5"], 1)],
        })
    if reference is None:
        raise ValueError("Chưa có dữ liệu cho câu hỏi này.")
    gold = [{
        "page_id": page, "image_url": _preview_url(repository, key, page),
    } for page in reference["relevant_pages"]]
    explanation = ""
    if key == "w5" and qid == "Q010":
        explanation = read_json(repository / "examples" / "q010.json")["explanation"]
        if snapshot == "local":
            explanation = "Trang 7 nêu phương pháp kiểm tra trong phòng thí nghiệm."
    elif key == "w4" and snapshot == "official":
        ids = reference.get("merged_question_ids", [])
        if len(ids) > 1:
            explanation = (
                f"ViDoRe v5 gộp {len(ids)} câu trùng nội dung (questionId: {', '.join(ids)}) "
                f"thành 1 truy vấn với {len(reference['relevant_pages'])} trang đúng."
            )
        else:
            explanation = "Truy vấn không trùng văn bản (1 questionId), giữ nguyên tập trang đúng như bộ chấm nội bộ."
    return {"question_id": qid, "query": reference["query"], "relevant_pages": gold,
            "methods": records, "explanation": explanation}


def reference_page(repository, key, page_id):
    if key == "w4":
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", page_id):
            raise ValueError("Mã trang không hợp lệ.")
        path = repository / "data" / "docvqa_images" / f"{page_id}.png"
        if not path.is_file():
            raise FileNotFoundError("Chưa có ảnh DocVQA cho trang này.")
        return path, None
    if key != "w5":
        raise ValueError("Bộ này chưa có ảnh trang trong repo.")
    match = re.fullmatch(r"FSKN_09_p([0-9]{3})", page_id)
    if not match or not 1 <= int(match[1]) <= 41:
        raise ValueError("Mã trang không hợp lệ.")
    return repository / "data" / "slides.pdf", int(match[1])
