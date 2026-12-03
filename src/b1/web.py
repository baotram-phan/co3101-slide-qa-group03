"""Vanilla frontend and local-demo APIs using the shared retrieval pipelines."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from threading import Lock
import re
import shutil
import subprocess
from uuid import uuid4

from fastapi import File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
import pymupdf

from .common import read_json
from .data import prepare_pdf
from .experiments import catalog, experiment, question, reference_page
from .pipeline import build_index

MAX_BYTES = 50 * 1024 * 1024


def install_web(app, root, index_lock, loaded):
    repository = Path(__file__).resolve().parents[2]
    frontend = repository / "App"
    jobs = {}
    jobs_lock = Lock()
    workers = ThreadPoolExecutor(max_workers=1, thread_name_prefix="slide-index")

    @asynccontextmanager
    async def lifecycle(_):
        yield
        workers.shutdown(wait=True, cancel_futures=True)

    app.router.lifespan_context = lifecycle

    def update(job_id, **changes):
        with jobs_lock:
            jobs[job_id].update(changes)

    def read_manifest(index_id):
        if not re.fullmatch(r"[a-f0-9]{64}", index_id):
            raise HTTPException(400, "Mã chỉ mục không hợp lệ.")
        path = root / "indexes" / index_id / "ready.json"
        if not path.is_file():
            raise HTTPException(404, "Chưa tìm thấy chỉ mục.")
        return read_json(path)["manifest"]

    def run_job(job_id, content, document_id, language, method, device):
        try:
            with index_lock:
                update(job_id, status="running", message="Đang trích ảnh PDF…")

                def render_progress(done, total):
                    update(job_id, progress=round(done / total * 20),
                           message=f"Đang trích trang {done}/{total}…")

                manifest = prepare_pdf(content, root, document_id, progress=render_progress)

                def index_progress(message, done, total):
                    update(job_id, progress=20 + round(done / max(total, 1) * 70),
                           message=f"{message} {done}/{total} trang")

                retriever, info = build_index(
                    manifest, root, method, language, device, progress=index_progress)
                loaded[info["index_id"]] = retriever, info
                update(job_id, status="complete", progress=100, message="Tài liệu đã sẵn sàng.",
                       index_id=info["index_id"], pages=len(manifest["pages"]))
        except FileNotFoundError:
            update(job_id, status="failed", message="Chưa tìm thấy Tesseract hoặc tệp dữ liệu. Xem hướng dẫn cài đặt.")
        except subprocess.TimeoutExpired:
            update(job_id, status="failed", message="OCR một trang vượt quá 120 giây. Hãy thử PDF nhỏ hơn.")
        except Exception as error:
            update(job_id, status="failed", message=f"Xử lý chưa hoàn tất. {error}")

    @app.get("/", include_in_schema=False)
    def home():
        html = (frontend / "index.html").read_text(encoding="utf-8")
        for name in ("app.js", "styles.css"):
            version = sha256((frontend / name).read_bytes()).hexdigest()[:12]
            html = html.replace(f"/assets/{name}", f"/assets/{name}?v={version}")
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    @app.get("/web/experiments")
    def list_experiments():
        return catalog(repository)

    @app.get("/web/experiments/{key}")
    def get_experiment(key: str, snapshot: str = "reference"):
        try:
            return experiment(repository, key, snapshot)
        except (ValueError, KeyError, FileNotFoundError) as error:
            raise HTTPException(404, str(error)) from error

    @app.get("/web/experiments/{key}/questions/{qid}")
    def get_question(key: str, qid: str, snapshot: str = "reference"):
        try:
            return question(repository, key, snapshot, qid)
        except (ValueError, KeyError, FileNotFoundError) as error:
            raise HTTPException(404, str(error)) from error

    @app.get("/web/experiments/{key}/pages/{page_id}")
    def get_reference_page(key: str, page_id: str):
        try:
            path, number = reference_page(repository, key, page_id)
            if number is None:
                return FileResponse(path, media_type="image/png")
            with pymupdf.open(path) as pdf:
                return Response(pdf[number - 1].get_pixmap(dpi=110).tobytes("png"), media_type="image/png")
        except (ValueError, FileNotFoundError, IndexError, pymupdf.FileDataError) as error:
            raise HTTPException(404, "Chưa có ảnh trang tương ứng trong repo.") from error

    @app.get("/web/capabilities")
    def capabilities():
        languages = []
        if shutil.which("tesseract"):
            result = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True, timeout=10)
            languages = [line.strip() for line in result.stdout.splitlines() if line.strip() in {"eng", "vie"}]
        cuda = False
        if find_spec("torch"):
            import torch
            cuda = torch.cuda.is_available()
        e5 = find_spec("sentence_transformers") is not None
        visual = cuda and find_spec("colpali_engine") is not None
        return {
            "languages": languages,
            "methods": [
                {"key": "bm25", "name": "OCR + BM25", "enabled": bool(languages),
                 "note": "Truy hồi theo từ khóa trên văn bản OCR." if languages else "Cần cài Tesseract và gói ngôn ngữ."},
                {"key": "e5", "name": "OCR + E5", "enabled": e5 and bool(languages),
                 "note": "Truy hồi ngữ nghĩa. Lần đầu cần tải trọng số mô hình." if e5 else "Cần cài nhóm thư viện text."},
                {"key": "colsmol", "name": "colSmol-500M", "enabled": visual,
                 "note": "Truy hồi bằng ảnh trang, FP16." if visual else "Cần môi trường GPU CUDA đã kiểm thử."},
            ],
        }

    @app.post("/web/jobs", status_code=202)
    def start_job(file: UploadFile = File(...), language: str = Form("vie"),
                  method: str = Form("bm25"), document_id: str = Form("document")):
        if method not in {"bm25", "e5", "colsmol"} or language not in {"vie", "eng"}:
            raise HTTPException(400, "Phương pháp hoặc ngôn ngữ không hợp lệ.")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", document_id):
            raise HTTPException(400, "Mã tài liệu gồm tối đa 80 chữ ASCII, số, dấu _ hoặc -.")
        content = file.file.read(MAX_BYTES + 1)
        if len(content) > MAX_BYTES:
            raise HTTPException(413, "PDF vượt giới hạn 50 MiB.")
        try:
            with pymupdf.open(stream=content, filetype="pdf") as pdf:
                if pdf.needs_pass or not len(pdf):
                    raise ValueError()
        except (ValueError, pymupdf.FileDataError):
            raise HTTPException(400, "Hãy chọn PDF hợp lệ, có trang và đã mở khóa.") from None
        with jobs_lock:
            if any(job["status"] in {"queued", "running"} for job in jobs.values()):
                raise HTTPException(409, "Đang xử lý một tài liệu. Hãy chờ hoàn tất rồi thử lại.")
            job_id = uuid4().hex
            jobs[job_id] = {"id": job_id, "status": "queued", "progress": 0,
                            "message": "Đang chuẩn bị xử lý…"}
            # Bound completed status records for this one-operator demo.
            if len(jobs) > 50:
                del jobs[next(iter(jobs))]
        device = "cuda:0" if method == "colsmol" else "cpu"
        workers.submit(run_job, job_id, content, document_id, language, method, device)
        return {"id": job_id}

    @app.get("/web/jobs/{job_id}")
    def job_status(job_id: str):
        with jobs_lock:
            if job_id not in jobs:
                raise HTTPException(404, "Phiên xử lý đã kết thúc. Hãy tạo lại chỉ mục.")
            return dict(jobs[job_id])

    @app.get("/web/indexes/{index_id}/pages")
    def list_pages(index_id: str):
        manifest = read_manifest(index_id)
        return [{"page_id": page["page_id"], "pdf_page": page["pdf_page"],
                 "image_url": f"/web/indexes/{index_id}/pages/{page['page_id']}"}
                for page in manifest["pages"]]

    @app.get("/web/indexes/{index_id}/pages/{page_id}")
    def page_image(index_id: str, page_id: str):
        manifest = read_manifest(index_id)
        page = next((page for page in manifest["pages"] if page["page_id"] == page_id), None)
        if page is None or not Path(page["image"]).is_file():
            raise HTTPException(404, "Chưa tìm thấy ảnh trang.")
        return FileResponse(page["image"], media_type="image/png")

    app.mount("/assets", StaticFiles(directory=frontend), name="web-assets")
