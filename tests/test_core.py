import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch

import pymupdf

from b1.common import Hit, fingerprint, read_json
from b1.data import annotation_agreement, prepare_pdf, read_labels, render_pdf
from b1.evaluation import compare_runs, evaluate
from b1.metrics import ndcg_at_k, recall_at_k
from b1.pipeline import build_index, reopen_index
from b1.retrievers import BM25, E5, ColSmol, tokenize


def sample_pdf():
    with pymupdf.open() as document:
        for text in ("Unique astronomy nebula telescope", "Unique cooking recipe kitchen",
                     "Unique computer network router"):
            page = document.new_page(width=500, height=200)
            page.insert_text((30, 90), text, fontsize=22)
        return document.tobytes()


class CoreTests(unittest.TestCase):
    def test_hand_metrics(self):
        self.assertEqual(ndcg_at_k(["a","b","c","d","e"], ["c"]), .5)
        self.assertEqual(recall_at_k(["a","b","c","d","e"], ["c"]), 1)
        self.assertAlmostEqual(ndcg_at_k(["x","a","y","b","z"], ["a","b"]), .6509209298)

    def test_duplicate_results_rejected(self):
        with self.assertRaises(ValueError):
            ndcg_at_k(["a","a"], ["a"])

    def test_multiple_relevant(self):
        self.assertEqual(recall_at_k(["a", "b"], ["a", "c"]), .5)

    def test_pdf_three_pages_in_order(self):
        colors = [(255,0,0),(0,255,0),(0,0,255)]
        with pymupdf.open() as document, tempfile.TemporaryDirectory() as directory:
            for color in colors:
                page = document.new_page(width=100,height=100)
                page.draw_rect(page.rect,fill=tuple(c / 255 for c in color))
            pages = render_pdf(document.tobytes(), directory)
            from PIL import Image
            self.assertEqual(len(pages),3)
            for i, row in enumerate(pages):
                self.assertEqual(row["pdf_page"],i+1)
                with Image.open(row["image"]) as image:
                    self.assertEqual(image.getpixel((50,50)),colors[i])

    def test_pdf_cache_changes_with_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf=sample_pdf()
            a=prepare_pdf(pdf,directory,"A")
            b=prepare_pdf(pdf,directory,"B")
            self.assertNotEqual(a["document_key"],b["document_key"])
            self.assertEqual(a,prepare_pdf(pdf,directory,"A"))

    def test_unicode_and_bm25(self):
        self.assertEqual(tokenize("THỰC PHẨM"), ["thực","phẩm"])
        bm25=BM25({"a":"telescope astronomy","b":"food kitchen","c":"computer router"})
        self.assertEqual(bm25.search("telescope")[0].page_id,"a")
        self.assertEqual(len(bm25.search("telescope")),3)

    def test_live_search_contract_three_branches(self):
        bm25=BM25({"a":"telescope astronomy","b":"food kitchen","c":"computer router"})
        # Validate actual search method code; E5 encoder and colSmol processor stand in for GPU models.
        import numpy as np
        e5=E5.__new__(E5)
        e5.page_ids=["a","b","c"]
        e5.index=np.eye(3)
        e5.model=Mock()
        e5.model.encode.return_value=np.array([[1.,0.,0.]])
        visual=ColSmol.__new__(ColSmol)
        visual.page_ids=["a","b","c"]
        visual.index=[None]*3
        visual.device="cpu"
        visual._encode=Mock()
        import contextlib
        visual.torch=Mock()
        visual.torch.inference_mode.return_value=contextlib.nullcontext()
        visual.processor=MagicMock()
        visual.processor.score_multi_vector.return_value.__getitem__.return_value.float.return_value.tolist.return_value=[1.,0.,0.]
        for retriever in (bm25,e5,visual):
            hits=retriever.search("telescope")
            self.assertEqual(hits[0].page_id,"a")
            self.assertTrue(all(isinstance(h,Hit) and isinstance(h.score,float) for h in hits))

    def test_labels_and_multirelevance(self):
        data=b"question_id,question_vi,page_id\nQ1,query,a\nQ1,query,b\n"
        queries,qrels=read_labels(data)
        self.assertEqual(qrels,{"Q1":{"a","b"}})
        with self.assertRaises(ValueError):
            read_labels(b"question_id,question_vi,page_id\nQ1,one,a\nQ1,two,b\n")

    def test_agreement(self):
        a=b"question_id,page_Tram\nQ1,1\nQ2,2\n"
        b=b"question_id,page_Loc\nQ1,1\nQ2,2\n"
        self.assertEqual(annotation_agreement(a,b)["cohens_kappa"],1)

    def test_evaluation_comparison_and_unknown_gold(self):
        retriever=BM25({"a":"telescope astronomy","b":"food kitchen","c":"computer router"})
        result=evaluate(retriever,{"Q1":"telescope"},{"Q1":{"a"}},"sample","bm25")
        self.assertEqual(result["summary"]["ndcg_at_5"],1)
        self.assertEqual(compare_runs([result,result])[0]["correct_top5"],1)
        result["summary"]["ndcg_at_5"]=.2
        with self.assertRaises(ValueError):
            compare_runs([result])
        with self.assertRaises(ValueError):
            evaluate(retriever,{"Q1":"telescope"},{"Q1":{"missing"}},"sample","bm25")

    def test_ocr_build_and_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest=prepare_pdf(sample_pdf(),directory)
            retriever,info=build_index(manifest,directory,"bm25","eng")
            self.assertFalse(info["cache_hit"])
            self.assertEqual(retriever.search("nebula")[0].page_id,"document_p001")
            reopened,loaded=reopen_index(directory,info["index_id"])
            self.assertTrue(loaded["cache_hit"])
            self.assertEqual(reopened.search("router")[0].page_id,"document_p003")
            self.assertTrue((Path(directory)/"indexes"/info["index_id"]/"build_measurement.json").exists())
