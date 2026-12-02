from dataclasses import asdict
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import pymupdf as fitz

from App.results import DATASETS, labeled_questions, load_runs, sample_runs
from src.extraction.image_extractor import extract_image_from_slides, iter_slide_images
from src.retrieval import BM25SlideIndex
from src.retrieval_metrics import ndcg_at_k, recall_at_k


class TestRequiredChecks(unittest.TestCase):
    def test_metrics_match_hand_calculation(self):
        ranking = ["p001", "p002", "p003", "p004", "p005"]
        self.assertAlmostEqual(ndcg_at_k(ranking, ["p003"]), 0.5)
        self.assertAlmostEqual(recall_at_k(ranking, ["p003"]), 1.0)

    def test_pdf_rasterization_preserves_content_order(self):
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
        with fitz.open() as pdf:
            for rgb in colors:
                page = pdf.new_page(width=160, height=90)
                page.draw_rect(page.rect, fill=tuple(channel / 255 for channel in rgb))
            contents = pdf.tobytes()
        with TemporaryDirectory() as temp:
            path = Path(temp) / "fixture.pdf"
            path.write_bytes(contents)
            output = Path(temp) / "images"
            output.mkdir()
            with patch("src.extraction.image_extractor.build_output_dir", return_value=str(output)):
                saved = extract_image_from_slides(path)
            self.assertEqual(len(saved), 3)
            for saved_path, (number, total, pixmap), expected in zip(saved, iter_slide_images(contents), colors, strict=True):
                self.assertEqual(total, 3)
                self.assertTrue(saved_path.endswith(f"_p{number:03d}.png"))
                for image_source in (saved_path, BytesIO(pixmap.tobytes("png"))):
                    with Image.open(image_source) as image:
                        self.assertEqual(image.getpixel((20, 20)), expected)

    def test_bm25_and_saved_vision_results_use_same_schema(self):
        dataset = DATASETS["W5"]
        example = sample_runs(dataset)["colSmol-500M"].queries["Q010"]
        visual, = load_runs("colsmol_vietnamese_results.json", json.dumps({
            "summary": {"method": "colSmol-500M", "dataset": "FSKN_09_Vietnamese_120"},
            "per_query": [asdict(example)],
        }).encode(), dataset)
        pages = {
            "FSKN_09_p007": "kiểm tra trong phòng thí nghiệm",
            "FSKN_09_p017": "virus và vi khuẩn",
            "FSKN_09_p019": "quy trình lưu trữ",
        }
        bm25 = BM25SlideIndex(pages).evaluate(example.question_id, example.query, [1])
        self.assertEqual(bm25.top5[0], "FSKN_09_p007")
        from_vision = visual.queries["Q010"]
        self.assertEqual(bm25.query, from_vision.query)
        self.assertEqual(bm25.relevant_pages, from_vision.relevant_pages)
        self.assertEqual(
            {key: type(value) for key, value in asdict(bm25).items()},
            {key: type(value) for key, value in asdict(from_vision).items()},
        )


class TestUploadFormats(unittest.TestCase):
    def test_docvqa_detail_only_export(self):
        run, = load_runs(
            "colsmol_docvqa_top5.json",
            b'[{"question_id":"57344","top5":["rnbx0223","hlhp0053","rqjw0081","trgj0223","gggn0226"]}]',
            DATASETS["W4"],
        )
        self.assertEqual(run.queries["57344"].top5[0], "rnbx0223")
        self.assertIsNone(run.summary.ndcg)

    def test_label_must_point_to_existing_pdf_page(self):
        contents = b"question_id,question_vi,pdf_page,page_id\nQ010,Test query,4,FSKN_09_p004\n"
        with self.assertRaisesRegex(ValueError, "ngoài phạm vi"):
            labeled_questions(contents, 3)

    def test_w5_summary_csv(self):
        contents = b"method,ndcg_at_5,recall_at_5,correct_top5,questions\nOCR + E5,0.8899,0.9750,117,120\n"
        run, = load_runs("comparison_vietnamese.csv", contents, DATASETS["W5"])
        self.assertEqual(run.summary.correct, 117)
        with self.assertRaisesRegex(ValueError, "bộ dữ liệu khác"):
            load_runs("comparison_vietnamese.csv", contents, DATASETS["W4"])
