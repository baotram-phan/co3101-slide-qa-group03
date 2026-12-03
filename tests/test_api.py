import tempfile
import unittest

from fastapi.testclient import TestClient

from b1.api import create_app
from test_core import sample_pdf


class APITests(unittest.TestCase):
    def test_upload_search_and_evaluate(self):
        with tempfile.TemporaryDirectory() as root:
            client=TestClient(create_app(root))
            self.assertEqual(client.get("/health").status_code,200)
            response=client.post("/indexes",data={"language":"eng","method":"bm25"},
                                 files={"file":("demo.pdf",sample_pdf(),"application/pdf")})
            self.assertEqual(response.status_code,200,response.text)
            index_id=response.json()["index_id"]
            response=client.post("/search",json={"index_id":index_id,"query":"telescope"})
            self.assertEqual(response.status_code,200,response.text)
            self.assertEqual(response.json()["hits"][0]["page_id"],"document_p001")
            labels=b"question_id,question_vi,page_id\nQ1,telescope,document_p001\n"
            response=client.post(f"/evaluate/{index_id}", data={"dataset":"sample"},
                                 files={"file":("labels.csv",labels,"text/csv")})
            self.assertEqual(response.status_code,200,response.text)
            self.assertEqual(response.json()["summary"]["ndcg_at_5"],1)

    def test_bad_index_and_query(self):
        with tempfile.TemporaryDirectory() as root:
            client=TestClient(create_app(root))
            self.assertEqual(client.post("/search",json={"index_id":"../x","query":"q"}).status_code,400)
            self.assertEqual(client.post("/search",json={"index_id":"a"*64,"query":""}).status_code,422)
