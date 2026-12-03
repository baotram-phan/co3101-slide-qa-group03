import platform
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from filelock import FileLock

from .common import fingerprint, read_json, write_json
from .data import ocr_image
from .retrievers import BM25, ColSmol, E5

METHODS = ("bm25", "e5", "colsmol")


def environment():
    packages = {}
    for package in ("torch", "torchvision", "transformers", "peft", "colpali-engine",
                    "sentence-transformers", "rank-bm25", "PyMuPDF"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            continue
    info = {"python": platform.python_version(), "packages": packages, "gpu": None}
    if "torch" in packages:
        import torch
        info.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0)
                    if torch.cuda.is_available() else None)
    return info


def sync(device):
    if device.startswith("cuda"):
        import torch
        torch.cuda.synchronize(device)


def build_index(manifest, root, method="bm25", language="vie", device="cpu", revision=None,
                progress=None):
    if method not in METHODS:
        raise ValueError(f"Phương pháp phải thuộc {METHODS}.")
    root = Path(root)
    settings = {"document_key": manifest["document_key"], "method": method,
                "language": language if method != "colsmol" else None,
                "device": device, "revision": revision,
                "packages": environment()["packages"], "implementation": 1}
    key = fingerprint(settings)
    directory = root / "indexes" / key
    directory.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with FileLock(str(directory / ".lock")):
        cache_hit = (directory / "ready.json").exists()
        if device.startswith("cuda"):
            import torch
            torch.cuda.reset_peak_memory_stats(device)
        pages = manifest["pages"]
        if method == "colsmol":
            if progress:
                progress("Đang nạp mô hình và tạo vector ảnh…", 0, len(pages))
            retriever = ColSmol({p["page_id"]: p["image"] for p in pages},
                                directory, device, revision)
        else:
            ocr_path = root / "ocr" / f'{manifest["document_key"]}_{language}_psm3.json'
            ocr_path.parent.mkdir(parents=True, exist_ok=True)
            with FileLock(str(ocr_path) + ".lock"):
                texts = read_json(ocr_path) if ocr_path.exists() else {}
                for number, page in enumerate(pages, 1):
                    pid = page["page_id"]
                    if pid not in texts:
                        texts[pid] = ocr_image(page["image"], language)
                        write_json(ocr_path, texts)
                    if progress:
                        progress("Đang nhận dạng chữ…", number, len(pages))
            ordered = {p["page_id"]: texts[p["page_id"]] for p in pages}
            write_json(directory / "texts.json", ordered)
            if progress:
                progress("Đang dựng chỉ mục truy hồi…", len(pages), len(pages))
            retriever = BM25(ordered) if method == "bm25" else E5(ordered, directory, device, revision)
        sync(device)
        elapsed = time.perf_counter() - started
        payload_bytes = None
        if method == "e5":
            payload_bytes = int(retriever.index.nbytes)
        elif method == "colsmol":
            payload_bytes = sum(v.numel() * v.element_size() for v in retriever.index)
        disk_bytes = sum(p.stat().st_size for p in directory.iterdir()
                         if p.suffix in {".pt", ".npy"} or p.name == "texts.json")
        info = {"index_id": key, "method": method, "settings": settings,
                "page_ids": retriever.page_ids, "environment": environment(),
                "cache_hit": cache_hit, "load_or_build_seconds": elapsed,
                "stored_bytes": disk_bytes,
                "stored_bytes_per_1000_pages": disk_bytes / len(pages) * 1000,
                "vector_payload_bytes": payload_bytes,
                "vector_payload_bytes_per_1000_pages": (
                    None if payload_bytes is None else payload_bytes / len(pages) * 1000),
                "peak_allocated_vram_bytes": None}
        if method == "colsmol":
            info["vectors_per_page"] = [int(v.shape[0]) for v in retriever.index]
            info["dimensions"] = int(retriever.index[0].shape[1])
        if device.startswith("cuda"):
            info["peak_allocated_vram_bytes"] = int(torch.cuda.max_memory_allocated(device))
        write_json(directory / "ready.json", {"manifest": manifest, "settings": settings})
        write_json(directory / ("load_measurement.json" if cache_hit else "build_measurement.json"), info)
    return retriever, info


def reopen_index(root, index_id):
    if len(index_id) != 64 or any(c not in "0123456789abcdef" for c in index_id):
        raise ValueError("Mã chỉ mục không hợp lệ.")
    record = read_json(Path(root) / "indexes" / index_id / "ready.json")
    settings = record["settings"]
    return build_index(record["manifest"], root, settings["method"],
                       settings["language"] or "vie", settings["device"], settings["revision"])
