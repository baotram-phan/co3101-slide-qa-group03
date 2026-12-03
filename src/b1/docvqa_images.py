"""Export page images from a local DocVQA Parquet file."""

import argparse
from io import BytesIO
import os
from pathlib import Path
import re
import tempfile

from filelock import FileLock
from PIL import Image

from .common import write_json


def extract_docvqa_images(source, directory, progress=None):
    import pyarrow.parquet as pq

    source, directory = Path(source), Path(directory)
    parquet = pq.ParquetFile(source)
    if not {"image_filename", "image"}.issubset(parquet.schema_arrow.names):
        raise ValueError("Parquet cần cột image_filename và image.")
    total = parquet.metadata.num_rows
    if not total:
        raise ValueError("Parquet không có trang nào.")
    directory.mkdir(parents=True, exist_ok=True)
    pages = []
    seen = set()
    with FileLock(str(directory / ".extract.lock")):
        for batch in parquet.iter_batches(batch_size=8, columns=["image_filename", "image"]):
            for row in batch.to_pylist():
                page_id = row["image_filename"]
                if not isinstance(page_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", page_id):
                    raise ValueError("Mã ảnh DocVQA không hợp lệ.")
                if page_id in seen:
                    raise ValueError(f"Trùng mã ảnh {page_id}.")
                image_data = row["image"]
                if not isinstance(image_data, dict) or not image_data.get("bytes"):
                    raise ValueError(f"Thiếu dữ liệu ảnh nhúng cho {page_id}.")
                path = directory / f"{page_id}.png"
                fd, temporary = tempfile.mkstemp(dir=directory, suffix=".tmp")
                os.close(fd)
                try:
                    with Image.open(BytesIO(image_data["bytes"])) as original:
                        with original.convert("RGB") as image:
                            image.save(temporary, format="PNG")
                            width, height = image.size
                    os.replace(temporary, path)
                finally:
                    Path(temporary).unlink(missing_ok=True)
                seen.add(page_id)
                pages.append({"page_id": page_id, "file": path.name, "width": width, "height": height})
                if progress:
                    progress(len(pages), total)
        write_json(directory / "manifest.json", {
            "dataset": "vidore/docvqa_test_subsampled",
            "source_file": source.name, "pages": pages,
        })
    return pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/docvqa_images"))
    args = parser.parse_args()

    def report(done, total):
        if done % 100 == 0 or done == total:
            print(f"Đã trích {done}/{total} ảnh.", flush=True)

    pages = extract_docvqa_images(args.parquet, args.output, report)
    print(f"Đã lưu {len(pages)} ảnh vào {args.output.resolve()}")


if __name__ == "__main__":
    main()
