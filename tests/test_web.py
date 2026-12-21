import tempfile
import time
import unittest
import re
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from b1.api import create_app
from b1.common import read_json, write_json
from b1.docvqa_images import extract_docvqa_images
from b1.experiments import _docvqa_official_runs, _docvqa_runs, question, reference_page
from test_core import sample_pdf


class WebTests(unittest.TestCase):
    def wait_for_job(self, client, job_id):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            response = client.get(f"/web/jobs/{job_id}")
            self.assertEqual(response.status_code, 200)
            job = response.json()
            if job["status"] in {"complete", "failed"}:
                return job
            time.sleep(0.02)
        self.fail("Job did not finish")

    def test_catalog_and_q010_match_confirmed_notebook(self):
        with tempfile.TemporaryDirectory() as root, TestClient(create_app(root)) as client:
            self.assertEqual(client.get("/").status_code, 200)
            for asset in ("app.js", "styles.css"):
                self.assertEqual(client.get(f"/assets/{asset}").status_code, 200)
            self.assertEqual([item["key"] for item in client.get("/web/experiments").json()], ["w5", "w4"])
            reference = client.get("/web/experiments/w5").json()
            self.assertEqual(reference["question_ids"], ["Q010"])
            self.assertEqual(reference["summaries"][1]["correct_top5"], 117)
            self.assertEqual(reference["system_cost"]["agreement"]["cohens_kappa"], 1.0)
            self.assertEqual(len(reference["system_cost"]["methods"]), 3)
            self.assertEqual([item["method"] for item in reference["system_cost"]["methods"]], ["bm25", "e5", "colsmol"])
            detail = client.get("/web/experiments/w5/questions/Q010").json()
            methods = detail["methods"]
            self.assertEqual([method["correct_ranks"] for method in methods], [[1], [1], []])
            self.assertEqual(methods[2]["hits"][0]["page_id"], "FSKN_09_p017")
            w4 = client.get("/web/experiments/w4").json()
            self.assertIn(len(w4["question_ids"]), (0, 500))
            self.assertEqual(w4["summaries"][2]["correct_top5"], 298)
            self.assertIsNone(w4["system_cost"])
            official_res = client.get("/web/experiments/w4?snapshot=official")
            self.assertEqual(official_res.status_code, 200)
            official = official_res.json()
            self.assertEqual(official["questions"], 451)
            self.assertIn(len(official["question_ids"]), (0, 451))
            self.assertEqual(official["summaries"][2]["ndcg_at_5"], 0.5845)
            if official["question_ids"]:
                self.assertEqual(official["summaries"][2]["correct_top5"], 296)
                q_detail = client.get("/web/experiments/w4/questions/65129?snapshot=official")
                self.assertEqual(q_detail.status_code, 200)
            else:
                self.assertIsNone(official["summaries"][2]["correct_top5"])
            self.assertIsNone(official["system_cost"])
            self.assertEqual(client.get("/web/experiments/w4?snapshot=local").status_code, 404)
            self.assertEqual(client.get("/web/experiments/w5/questions/Q999").status_code, 404)

    def test_frontend_asset_version_changes_with_content(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as root, TestClient(create_app(root)) as client:
            response = client.get("/")
            self.assertEqual(response.headers["cache-control"], "no-store")
            version = re.search(r"/assets/app.js\?v=([a-f0-9]+)", response.text)[1]
            original_read = Path.read_bytes

            def changed_script(path):
                content = original_read(path)
                return content + b"\n// changed asset" if path.name == "app.js" else content

            with patch.object(Path, "read_bytes", changed_script):
                updated = client.get("/")
            self.assertNotIn(f"/assets/app.js?v={version}", updated.text)
            self.assertIn('id="system-cost-panel"', response.text)
            self.assertIn('id="cost-highlights"', response.text)
            self.assertIn('id="cost-body"', response.text)
            script = client.get("/assets/app.js").text
            self.assertNotIn("entry.week", script)
            self.assertNotIn("data.week", script)
            self.assertNotIn("innerHTML", script)
            self.assertIn("system-cost-panel", script)
            self.assertIn("Evaluator ViDoReQA v5.0.0", script)

    def test_docvqa_query_join_preserves_exports_and_checks_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            repository = Path(folder)
            rows = [{
                "question_id": str(number), "query": f"Question {number}",
                "relevant_pages": [f"page{number}"],
                "top5": [f"page{number}", "other1", "other2", "other3", "other4"],
            } for number in range(500)]
            summary = {
                "dataset": "vidore/docvqa_test_subsampled", "split": "test",
                "pages": 500, "questions": 500, "ndcg_at_5": 1.0, "recall_at_5": 1.0,
            }
            write_json(repository / "outputs" / "bm25_docvqa_results.json",
                       {"summary": {**summary, "method": "bm25"}, "per_query": rows})
            visual_rows = [{key: value for key, value in row.items() if key != "query"} for row in rows]
            visual_path = repository / "outputs" / "colsmol_docvqa_results.json"
            visual = {"summary": {**summary, "method": "colsmol"}, "per_query": visual_rows}
            write_json(visual_path, visual)
            result = _docvqa_runs(repository)
            self.assertEqual(result["colsmol"]["per_query"][0]["query"], "Question 0")
            self.assertNotIn("query", read_json(visual_path)["per_query"][0])
            visual["per_query"][0]["relevant_pages"] = ["other1"]
            write_json(visual_path, visual)
            with self.assertRaisesRegex(ValueError, "cùng bộ dữ liệu"):
                _docvqa_runs(repository)
            self.assertFalse(_docvqa_runs(Path(folder) / "empty"))

    def test_docvqa_official_runs_merges_duplicate_queries(self):
        from unittest.mock import patch
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as folder:
            repository = Path(folder)
            write_json(repository / "examples" / "reference_results.json",
                       read_json(repo_root / "examples" / "reference_results.json"))
            self.assertEqual(_docvqa_official_runs(repository), {})
            mock_rows = [
                {"question_id": "101", "query": "What is the total?", "relevant_pages": ["p1"],
                 "top5": ["p2", "x1", "x2", "x3", "x4"]},
                {"question_id": "102", "query": "What is the total?", "relevant_pages": ["p2"],
                 "top5": ["p2", "x1", "x2", "x3", "x4"]},
                {"question_id": "103", "query": "Who signed the letter?", "relevant_pages": ["p3"],
                 "top5": ["y1", "y2", "y3", "y4", "y5"]},
            ]
            fake_saved = {
                method: {"summary": {"dataset": "vidore/docvqa_test_subsampled", "pages": 500, "questions": 500,
                                     "method": method, "ndcg_at_5": 0.5, "recall_at_5": 0.5},
                         "per_query": mock_rows}
                for method in ("bm25", "e5", "colsmol")
            }
            with patch("b1.experiments._docvqa_runs", return_value=fake_saved):
                official = _docvqa_official_runs(repository)
                self.assertEqual(list(official), ["bm25", "e5", "colsmol"])
                self.assertEqual(official["colsmol"]["summary"]["ndcg_at_5"], 0.5845)
                self.assertEqual(official["colsmol"]["summary"]["questions"], 451)
                self.assertEqual(official["colsmol"]["summary"]["correct_top5"], 1)
                per_query = official["colsmol"]["per_query"]
                self.assertEqual([row["question_id"] for row in per_query], ["101", "103"])
                self.assertEqual(per_query[0]["merged_question_ids"], ["101", "102"])
                self.assertEqual(per_query[0]["relevant_pages"], ["p1", "p2"])

                merged_detail = question(repository, "w4", "official", "101")
                self.assertEqual([p["page_id"] for p in merged_detail["relevant_pages"]], ["p1", "p2"])
                self.assertEqual(merged_detail["methods"][0]["correct_ranks"], [1])
                self.assertIn("101, 102", merged_detail["explanation"])
                self.assertIn("2 trang đúng", merged_detail["explanation"])

                single_detail = question(repository, "w4", "official", "103")
                self.assertIn("1 questionId", single_detail["explanation"])

    def test_docvqa_parquet_images_and_preview_route(self):
        from unittest.mock import patch
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as folder:
            repository = Path(folder)
            directory = repository / "data" / "docvqa_images"
            rows = []
            colors = {"rnbx0223": (255, 0, 0), "lflm0081": (0, 255, 0)}
            for page_id, color in colors.items():
                with Image.new("RGB", (20, 10), color) as image, BytesIO() as stream:
                    image.save(stream, format="PNG")
                    rows.append({"image_filename": page_id, "image": {"bytes": stream.getvalue(), "path": None}})
            source = repository / "test.parquet"
            pq.write_table(pa.Table.from_pylist(rows), source)
            pages = extract_docvqa_images(source, directory)
            self.assertEqual([page["page_id"] for page in pages], list(colors))
            for page_id, expected in colors.items():
                path, number = reference_page(repository, "w4", page_id)
                self.assertIsNone(number)
                with Image.open(path) as image:
                    self.assertEqual(image.getpixel((0, 0)), expected)
                with TestClient(create_app(repository / "cache")) as client:
                    with patch("b1.web.reference_page", return_value=(path, None)):
                        response = client.get(f"/web/experiments/w4/pages/{page_id}")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.content, path.read_bytes())
            with self.assertRaises(ValueError):
                reference_page(repository, "w4", "../private")
            rows[1]["image_filename"] = rows[0]["image_filename"]
            pq.write_table(pa.Table.from_pylist(rows), source)
            with self.assertRaisesRegex(ValueError, "Trùng mã ảnh"):
                extract_docvqa_images(source, directory)

    def test_background_ocr_search_images_and_evaluation(self):
        with tempfile.TemporaryDirectory() as root, TestClient(create_app(root)) as client:
            response = client.post("/web/jobs", data={"language": "eng", "method": "bm25"},
                                   files={"file": ("test.pdf", sample_pdf(), "application/pdf")})
            self.assertEqual(response.status_code, 202, response.text)
            job = self.wait_for_job(client, response.json()["id"])
            self.assertEqual(job["status"], "complete", job)
            self.assertEqual(job["progress"], 100)
            self.assertEqual(job["pages"], 3)
            index = job["index_id"]
            pages = client.get(f"/web/indexes/{index}/pages").json()
            self.assertEqual([page["pdf_page"] for page in pages], [1, 2, 3])
            for page in pages:
                image = client.get(page["image_url"])
                self.assertEqual(image.headers["content-type"], "image/png")
                with Image.open(BytesIO(image.content)) as decoded:
                    self.assertGreater(decoded.width, 0)
            for query, expected in [("telescope", "document_p001"), ("router", "document_p003")]:
                result = client.post("/search", json={"index_id": index, "query": query}).json()
                self.assertEqual(len(result["hits"]), 3)
                self.assertEqual(result["hits"][0]["page_id"], expected)
            labels = b"question_id,question_vi,page_id\nQ1,telescope,document_p001\n"
            evaluation = client.post(f"/evaluate/{index}", data={"dataset": "sample"},
                                     files={"file": ("labels.csv", labels, "text/csv")})
            self.assertEqual(evaluation.status_code, 200, evaluation.text)
            self.assertEqual(evaluation.json()["summary"]["ndcg_at_5"], 1)
            invalid = labels.replace(b"document_p001", b"document_p999")
            failed = client.post(f"/evaluate/{index}", data={"dataset": "sample"},
                                 files={"file": ("bad.csv", invalid, "text/csv")})
            self.assertEqual(failed.status_code, 400)
            malformed = client.post(f"/evaluate/{index}", data={"dataset": "sample"},
                                    files={"file": ("missing.csv", b"question_id,question_vi,page_id\nQ1,test\n", "text/csv")})
            self.assertEqual(malformed.status_code, 400)
            self.assertEqual(client.post("/search", json={"index_id": index, "query": "  "}).status_code, 400)
            self.assertEqual(client.get(f"/web/indexes/{index}/pages/missing").status_code, 404)
            self.assertEqual(client.get("/web/indexes/not-an-index/pages").status_code, 400)

    def test_invalid_pdf_is_rejected_before_job_creation(self):
        with tempfile.TemporaryDirectory() as root, TestClient(create_app(root)) as client:
            response = client.post("/web/jobs", files={"file": ("wrong.pdf", b"not pdf", "application/pdf")})
            self.assertEqual(response.status_code, 400, response.text)
            self.assertEqual(client.get("/web/jobs/unknown").status_code, 404)
            self.assertEqual(client.get("/web/experiments/w5/pages/FSKN_09_p999").status_code, 404)

    def test_failed_ocr_job_can_be_retried(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as root, TestClient(create_app(root)) as client:
            with patch("b1.pipeline.ocr_image", side_effect=FileNotFoundError()):
                response = client.post("/web/jobs", data={"language": "eng"},
                                       files={"file": ("test.pdf", sample_pdf(), "application/pdf")})
                job = self.wait_for_job(client, response.json()["id"])
                self.assertEqual(job["status"], "failed")
                self.assertIn("Tesseract", job["message"])
            response = client.post("/web/jobs", data={"language": "eng"},
                                   files={"file": ("test.pdf", sample_pdf(), "application/pdf")})
            job = self.wait_for_job(client, response.json()["id"])
            self.assertEqual(job["status"], "complete", job)
