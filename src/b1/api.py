import os
from dataclasses import asdict
from pathlib import Path
from threading import RLock

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .data import prepare_pdf, read_labels
from .evaluation import evaluate
from .pipeline import build_index, reopen_index


class SearchRequest(BaseModel):
    index_id: str
    query: str = Field(min_length=1, max_length=4000)
    k: int = Field(default=5, ge=1, le=20)


def create_app(root=None):
    app = FastAPI(title="CO3101 B1", version="0.1.0")
    root = Path(root or os.environ.get("B1_DATA_DIR", ".b1"))
    lock, loaded = RLock(), {}

    def get_index(index_id):
        if index_id not in loaded:
            loaded[index_id] = reopen_index(root, index_id)
        return loaded[index_id]

    def fail(error):
        if isinstance(error, FileNotFoundError):
            return HTTPException(404, "Không tìm thấy chỉ mục hoặc thiếu tệp dữ liệu.")
        if isinstance(error, (ValueError, KeyError, UnicodeError)):
            return HTTPException(400, str(error))
        if isinstance(error, ImportError):
            return HTTPException(503, "Chưa cài nhóm thư viện cần cho phương pháp này.")
        return HTTPException(500, str(error))

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/indexes")
    def index(file: UploadFile = File(...), method: str = Form("bm25"),
              language: str = Form("eng"), device: str = Form("cpu"),
              document_id: str = Form("document")):
        content = file.file.read(50 * 1024 * 1024 + 1)
        if len(content) > 50 * 1024 * 1024:
            raise HTTPException(413, "PDF vượt giới hạn 50 MiB của API demo.")
        try:
            with lock:
                manifest = prepare_pdf(content, root, document_id)
                retriever, info = build_index(manifest, root, method, language, device)
                loaded[info["index_id"]] = (retriever, info)
                return info
        except Exception as error:
            raise fail(error) from error

    @app.post("/search")
    def search(request: SearchRequest):
        try:
            with lock:
                retriever, _ = get_index(request.index_id)
                if not request.query.strip():
                    raise ValueError("Hãy nhập câu hỏi.")
                return {"query": request.query,
                        "hits": [asdict(h) for h in retriever.search(request.query, request.k)]}
        except Exception as error:
            raise fail(error) from error

    @app.post("/evaluate/{index_id}")
    def score(index_id: str, dataset: str = Form(...), file: UploadFile = File(...)):
        try:
            with lock:
                retriever, info = get_index(index_id)
                queries, qrels = read_labels(file.file.read())
                result = evaluate(retriever, queries, qrels, dataset, info["method"],
                                  info["settings"]["device"])
                result["run_config"] = info
                return result
        except Exception as error:
            raise fail(error) from error

    from .web import install_web
    install_web(app, root, lock, loaded)
    return app


app = create_app()
