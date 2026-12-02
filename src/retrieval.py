"""OCR, BM25 and shared representations for slide retrieval."""

from dataclasses import dataclass
from itertools import islice
import re
import unicodedata

import pytesseract
from PIL import Image
from rank_bm25 import BM25Okapi

from src.extraction.image_extractor import iter_slide_images
from src.retrieval_metrics import ndcg_at_k, recall_at_k


def tokenize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.findall(r"[^\W_]+", text)


@dataclass(frozen=True)
class QueryResult:
    question_id: str
    query: str
    relevant_pages: tuple[str, ...]
    top5: tuple[str, ...]
    ndcg_at_5: float | None = None
    recall_at_5: float | None = None

    @classmethod
    def from_ranking(cls, question_id, query, relevant_pages, ranked_pages):
        ranking = tuple(islice(ranked_pages, 5))
        gold = tuple(relevant_pages)
        ndcg = ndcg_at_k(ranking, gold) if gold else None
        recall = recall_at_k(ranking, gold) if gold else None
        return cls(question_id, query, gold, ranking, ndcg, recall)


@dataclass(frozen=True)
class PageHit:
    page_number: int
    page_id: str
    score: float


class BM25SlideIndex:
    def __init__(self, pages):
        """Index ordered (page ID, OCR text) pairs with the W6 BM25 settings."""
        self.page_ids = tuple(pages)
        if not self.page_ids:
            raise ValueError("Cần ít nhất một trang để tạo chỉ mục.")
        tokenized = [tokenize(text) for text in pages.values()]
        self.empty_pages = sum(not tokens for tokens in tokenized)
        if self.empty_pages == len(tokenized):
            raise ValueError("OCR không đọc được chữ trên PDF. Hãy kiểm tra ngôn ngữ và chất lượng ảnh.")
        self._bm25 = BM25Okapi(tokenized, k1=1.5, b=0.75)

    def search(self, query, k=5):
        tokens = tokenize(query)
        if not tokens:
            raise ValueError("Hãy nhập câu hỏi có chữ hoặc số.")
        if k < 1:
            raise ValueError("k phải lớn hơn 0.")
        scores = self._bm25.get_scores(tokens)
        order = sorted(range(len(self.page_ids)), key=lambda i: (-scores[i], i))
        return [PageHit(i + 1, self.page_ids[i], float(scores[i])) for i in order[:k]]

    def evaluate(self, question_id, query, page_numbers):
        gold = []
        for page in page_numbers:
            if not 1 <= page <= len(self.page_ids):
                raise ValueError(f"Nhãn trang {page} nằm ngoài PDF ({len(self.page_ids)} trang).")
            gold.append(self.page_ids[page - 1])
        if not gold:
            raise ValueError("Cần ít nhất một trang đáp án.")
        hits = self.search(query)
        return QueryResult.from_ranking(question_id, query, gold, (hit.page_id for hit in hits))


def build_pdf_index(pdf, language, *, deck_name="slide", progress=None):
    if language not in {"vie", "eng"}:
        raise ValueError("Chọn ngôn ngữ OCR vie hoặc eng.")
    try:
        languages = pytesseract.get_languages()
    except pytesseract.TesseractNotFoundError as exc:
        raise ValueError("Máy chưa có Tesseract hoặc chưa thêm vào PATH. Xem hướng dẫn trong README.") from exc
    if language not in languages:
        raise ValueError(f"Tesseract chưa có dữ liệu ngôn ngữ {language}. Xem hướng dẫn trong README.")

    pages = {}
    for page_number, total, pixmap in iter_slide_images(pdf):
        try:
            with Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples) as image:
                text = pytesseract.image_to_string(image, lang=language, config="--psm 3", timeout=120)
        except (RuntimeError, pytesseract.TesseractError) as exc:
            raise ValueError(f"OCR trang {page_number} thất bại. Kiểm tra Tesseract và thử lại.") from exc
        pages[f"{deck_name}_p{page_number:03d}"] = text
        if progress:
            progress(page_number, total)
    return BM25SlideIndex(pages)
