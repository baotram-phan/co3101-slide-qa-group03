import csv
import hashlib
import io
import re
import subprocess
from collections import Counter
from pathlib import Path

import pymupdf
from filelock import FileLock
from PIL import Image

from .common import read_json, write_json


def render_pdf(pdf_bytes, directory, document_id="document", dpi=144, progress=None):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", document_id):
        raise ValueError("Mã tài liệu chỉ gồm chữ ASCII, số, dấu _ hoặc -.")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    pages = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        if document.needs_pass or not len(document):
            raise ValueError("PDF bị khóa hoặc không có trang.")
        for number, page in enumerate(document, 1):
            pid = f"{document_id}_p{number:03d}"
            path = directory / f"{pid}.png"
            page.get_pixmap(dpi=dpi, alpha=False).save(str(path))
            pages.append({"page_id": pid, "pdf_page": number, "image": str(path.resolve())})
            if progress:
                progress(number, len(document))
    return pages


def prepare_pdf(pdf_bytes, root, document_id="document", dpi=144, progress=None):
    digest = hashlib.sha256(pdf_bytes).hexdigest()
    from .common import fingerprint
    key = fingerprint({"pdf": digest, "document_id": document_id, "dpi": dpi, "render": 1})
    folder = Path(root) / "documents" / key
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / ".lock")):
        manifest = folder / "manifest.json"
        if manifest.exists():
            value = read_json(manifest)
            if all(Path(p["image"]).is_file() for p in value["pages"]):
                if progress:
                    progress(len(value["pages"]), len(value["pages"]))
                return value
        pages = render_pdf(pdf_bytes, folder / "pages", document_id, dpi, progress)
        value = {"document_key": key, "document_id": document_id, "pdf_sha256": digest,
                 "dpi": dpi, "pages": pages}
        write_json(manifest, value)
        return value


def ocr_image(path, language="vie"):
    if language not in {"vie", "eng", "eng+vie"}:
        raise ValueError("Ngôn ngữ OCR phải là vie, eng hoặc eng+vie.")
    with Image.open(path) as image, io.BytesIO() as buffer:
        image.convert("RGB").save(buffer, format="PNG")
        result = subprocess.run(
            ["tesseract", "stdin", "stdout", "-l", language, "--psm", "3"],
            input=buffer.getvalue(), capture_output=True, timeout=120,
        )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace"))
    return result.stdout.decode("utf-8")


def read_labels(csv_bytes):
    rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
    if not rows:
        raise ValueError("CSV nhãn rỗng.")
    required = {"question_id", "question_vi", "page_id"}
    if not required.issubset(rows[0]):
        raise ValueError(f"CSV cần các cột {sorted(required)}.")
    queries, qrels = {}, {}
    for row in rows:
        if None in row or any(row.get(column) is None for column in required):
            raise ValueError("CSV có dòng thiếu ô hoặc lệch số cột. Kiểm tra dấu phẩy và các nhãn trang.")
        qid, query, pid = (row[c].strip() for c in ("question_id", "question_vi", "page_id"))
        if not qid or not query or not pid:
            raise ValueError("Mã câu, câu hỏi và mã trang phải được điền.")
        if qid in queries and queries[qid] != query:
            raise ValueError(f"Cùng mã {qid} nhưng khác câu hỏi.")
        queries[qid] = query
        qrels.setdefault(qid, set()).add(pid)
    return queries, qrels


def annotation_agreement(tram_bytes, loc_bytes):
    def load(content, column):
        rows = list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))
        labels = {}
        for row in rows:
            qid = row["question_id"].strip()
            page = int(row[column])
            if qid in labels or not qid or page < 1:
                raise ValueError("Nhãn trùng mã, thiếu mã hoặc trang không hợp lệ.")
            labels[qid] = page
        return labels
    tram, loc = load(tram_bytes, "page_Tram"), load(loc_bytes, "page_Loc")
    if not tram or tram.keys() != loc.keys():
        raise ValueError("Hai file phải có cùng tập mã câu hỏi.")
    n = len(tram)
    matches = sum(tram[q] == loc[q] for q in tram)
    a, b = Counter(tram.values()), Counter(loc.values())
    expected = sum(a[p] * b[p] for p in a.keys() | b.keys()) / n**2
    return {"questions": n, "matching_labels": matches, "agreement_rate": matches / n,
            "cohens_kappa": None if expected == 1 else (matches / n - expected) / (1 - expected),
            "disagreements": [q for q in tram if tram[q] != loc[q]]}
