"""Load the group's exported results and the embedded presentation example."""

import csv
from dataclasses import dataclass, replace
from io import StringIO
import json
from pathlib import Path
import re
from statistics import mean

from src.retrieval import QueryResult


@dataclass(frozen=True)
class Dataset:
    key: str
    name: str
    questions: int
    pages: int


@dataclass(frozen=True)
class Summary:
    ndcg: float | None = None
    recall: float | None = None
    correct: int | None = None
    questions: int | None = None

    def with_fallback(self, other):
        return Summary(
            self.ndcg if self.ndcg is not None else other.ndcg,
            self.recall if self.recall is not None else other.recall,
            self.correct if self.correct is not None else other.correct,
            self.questions if self.questions is not None else other.questions,
        )


@dataclass(frozen=True)
class Run:
    method: str
    summary: Summary
    queries: dict[str, QueryResult]


DATASETS = {
    "W5": Dataset("W5", "Slide tiếng Việt · FSKN 09", 120, 41),
    "W4": Dataset("W4", "DocVQA · test subsampled", 500, 500),
}
METHODS = ("OCR + BM25", "OCR + E5", "colSmol-500M")
SAMPLE_METRICS = {
    "W5": [(0.8028, 0.8917, 107), (0.8899, 0.9750, 117), (0.5215, 0.6417, 77)],
    "W4": [(0.3042, 0.3380, 169), (0.2090, 0.2500, 125), (0.5286, 0.5960, 298)],
}
Q010 = "Theo bài giảng, cần sử dụng phương pháp nào để xác định những vấn đề an toàn thực phẩm không thể nhận biết trực tiếp?"
# W6 notebook, saved output of the comparison cell.
Q010_RANKINGS = [(7, 38, 6, 3, 28), (7, 6, 22, 41, 38), (17, 26, 36, 3, 40)]


def sample_runs(dataset):
    runs = {}
    for method, metrics, ranking in zip(METHODS, SAMPLE_METRICS[dataset.key], Q010_RANKINGS):
        queries = {}
        if dataset.key == "W5":
            pages = (f"FSKN_09_p{page:03d}" for page in ranking)
            queries["Q010"] = QueryResult.from_ranking("Q010", Q010, ("FSKN_09_p007",), pages)
        runs[method] = Run(method, Summary(*metrics, dataset.questions), queries)
    return runs


def csv_rows(contents):
    reader = csv.DictReader(StringIO(contents.decode("utf-8-sig"), newline=""))
    if not reader.fieldnames:
        raise ValueError("CSV trống hoặc thiếu hàng tiêu đề.")
    rows = list(reader)
    if not rows:
        raise ValueError("CSV không có dòng dữ liệu.")
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("CSV có dòng lệch số cột. Hãy kiểm tra dấu phẩy và dấu ngoặc kép.")
    return rows


def _field(row, *names):
    return next((row[name] for name in names if row.get(name) not in (None, "")), None)


def _method(label, filename):
    value = f"{label or ''} {filename}".casefold()
    if "bm25" in value:
        return METHODS[0]
    if re.search(r"\be5\b|multilingual.e5", value):
        return METHODS[1]
    if "colsmol" in value:
        return METHODS[2]
    raise ValueError("Chưa xác định được phương pháp. Điền method hoặc tên file chứa bm25, e5 hoặc colsmol.")


def _metric(value):
    if value is None:
        return None
    number = float(value)
    if not 0 <= number <= 1:
        raise ValueError("nDCG@5 và Recall@5 phải nằm trong khoảng 0–1.")
    return number


def _summary(row, dataset, filename):
    marker = f"{row.get('dataset', '')} {filename}".casefold()
    if (dataset.key == "W5" and "docvqa" in marker) or (
        dataset.key == "W4" and any(token in marker for token in ("fskn", "vietnamese"))
    ):
        raise ValueError("Tệp thuộc bộ dữ liệu khác. Hãy chọn đúng W4 hoặc W5.")
    count = _field(row, "questions", "num_questions", "n_questions", "num_queries", "n_queries")
    pages = _field(row, "pages", "num_pages", "n_pages", "num_candidates")
    if count is not None and int(str(count)) != dataset.questions:
        raise ValueError(f"Số câu trong tệp khác {dataset.questions} câu của {dataset.key}.")
    if pages is not None and int(str(pages)) != dataset.pages:
        raise ValueError(f"Số trang trong tệp khác {dataset.pages} trang của {dataset.key}.")
    correct = _field(row, "correct_top5", "correct_at_5", "hits_at_5", "hit_count")
    if correct is not None:
        correct = int(str(correct))
        if not 0 <= correct <= dataset.questions:
            raise ValueError("Số câu đúng top 5 vượt phạm vi của bộ dữ liệu.")
    return Summary(
        _metric(_field(row, "ndcg_at_5", "ndcg@5", "ndcg@k", "mean_ndcg")),
        _metric(_field(row, "recall_at_5", "recall@5", "recall@k", "mean_recall")),
        correct,
        int(count) if count is not None else None,
    )


def _ids(values, field):
    if values is None:
        return ()
    if not isinstance(values, list):
        values = [values]
    ids = []
    for value in values:
        if isinstance(value, dict):
            value = _field(value, "page_id", "doc_id", "document_id", "page")
        if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value).strip():
            raise ValueError(f"Mã trang trong {field} không hợp lệ.")
        ids.append(str(value).strip())
    return tuple(ids)


def _queries(rows):
    if not isinstance(rows, list):
        raise ValueError("Chi tiết truy vấn phải là một danh sách.")
    queries = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi mục truy vấn phải là một đối tượng JSON.")
        question_id = _field(row, "question_id", "query_id", "qid")
        if question_id is None or not str(question_id).strip():
            raise ValueError("Thiếu mã câu hỏi trong chi tiết truy vấn.")
        question_id = str(question_id).strip()
        if question_id in queries:
            raise ValueError(f"Trùng mã câu hỏi {question_id}.")
        query = _field(row, "query", "question", "question_vi") or ""
        if not isinstance(query, str):
            raise ValueError(f"Nội dung câu hỏi {question_id} phải là văn bản.")
        gold = _ids(_field(row, "relevant_pages", "relevant_page", "gold_page_id", "gt_page_id"), "relevant_pages")
        top5 = _ids(_field(row, "top5", "top_5", "retrieved_pages", "ranked_pages"), "top5")[:5]
        if len(top5) != len(set(top5)):
            raise ValueError(f"Top 5 của {question_id} có trang bị lặp.")
        queries[question_id] = QueryResult.from_ranking(question_id, query, gold, top5)
    return queries


def load_runs(filename, contents, dataset):
    if Path(filename).suffix.lower() == ".csv":
        return [
            Run(_method(row.get("method"), ""), _summary(row, dataset, filename), {})
            for row in csv_rows(contents)
        ]

    payload = json.loads(contents.decode("utf-8-sig"))
    if isinstance(payload, list):
        metadata, rows = {}, payload
    elif isinstance(payload, dict):
        metadata = payload.get("summary", payload)
        if not isinstance(metadata, dict):
            raise ValueError("summary phải là một đối tượng JSON.")
        rows = _field(payload, "per_query", "results", "details") or []
    else:
        raise ValueError("JSON phải là một đối tượng hoặc danh sách kết quả.")

    method = _method(metadata.get("method"), filename)
    summary = _summary(metadata, dataset, filename)
    queries = _queries(rows)
    if len(queries) > dataset.questions:
        raise ValueError(f"Tệp có nhiều hơn {dataset.questions} truy vấn của {dataset.key}.")
    if len(queries) == dataset.questions and all(row.relevant_pages for row in queries.values()):
        computed = Summary(
            mean(row.ndcg_at_5 for row in queries.values()),
            mean(row.recall_at_5 for row in queries.values()),
            sum(bool(set(row.top5).intersection(row.relevant_pages)) for row in queries.values()),
            len(queries),
        )
        summary = summary.with_fallback(computed)
    return [Run(method, summary, queries)]


def merge_run(previous, incoming):
    """Combine a method's summary and detail exports without replacing existing evidence."""
    if previous is None:
        return incoming
    queries = dict(previous.queries)
    for qid, row in incoming.queries.items():
        if qid not in queries:
            queries[qid] = row
            continue
        before = queries[qid]
        for a, b in ((before.query, row.query), (set(before.relevant_pages), set(row.relevant_pages)), (before.top5, row.top5)):
            if a and b and a != b:
                raise ValueError(f"Hai tệp {incoming.method} có kết quả khác nhau cho {qid}.")
        queries[qid] = QueryResult.from_ranking(
            qid, before.query or row.query, before.relevant_pages or row.relevant_pages, before.top5 or row.top5
        )

    for key, title in (("ndcg", "nDCG@5"), ("recall", "Recall@5"), ("correct", "số câu đúng top 5")):
        a, b = getattr(previous.summary, key), getattr(incoming.summary, key)
        if a is not None and b is not None and abs(a - b) > 0.000051:
            raise ValueError(f"Hai tệp {incoming.method} có {title} khác nhau.")
    return replace(previous, summary=previous.summary.with_fallback(incoming.summary), queries=queries)


def labeled_questions(contents, page_count):
    questions = []
    seen = set()
    for line, row in enumerate(csv_rows(contents), start=2):
        qid = (row.get("question_id") or f"Q{line - 1:03d}").strip()
        query = (_field(row, "question_vi", "query", "question") or "").strip()
        label = (_field(row, "pdf_page", "page_id") or "").strip()
        match = re.fullmatch(r"(?:.*?p)?([0-9]+)", label)
        if not qid or qid in seen or not query or not match:
            raise ValueError(f"Dòng {line}: kiểm tra mã câu hỏi, nội dung và nhãn trang.")
        page = int(match[1])
        if not 1 <= page <= page_count:
            raise ValueError(f"Dòng {line}: trang {page} ngoài phạm vi PDF (1–{page_count}).")
        if row.get("pdf_page") and row.get("page_id"):
            page_id = re.fullmatch(r"(?:.*?p)?([0-9]+)", row["page_id"].strip())
            if not page_id or page != int(page_id[1]):
                raise ValueError(f"Dòng {line}: pdf_page và page_id chỉ hai trang khác nhau.")
        questions.append((qid, query, (page,)))
        seen.add(qid)
    return questions
