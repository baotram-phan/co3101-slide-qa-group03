from pathlib import Path

import pymupdf as fitz


def build_output_dir(slide_deck):
    """Create the default image directory for a slide deck."""
    root_path = Path(__file__).resolve().parents[2]
    output_path = root_path / "data" / "extracted_images" / slide_deck
    output_path.mkdir(parents=True, exist_ok=True)
    return str(output_path)


def _open_slides(source):
    if isinstance(source, bytes):
        return fitz.open(stream=source, filetype="pdf")
    return fitz.open(source)


def iter_slide_images(source, *, dpi=200, limit=None):
    """Yield (one-based page number, total pages, pixmap) in PDF order."""
    with _open_slides(source) as doc:
        if doc.needs_pass:
            raise ValueError("PDF có mật khẩu. Hãy tải bản đã mở khóa.")
        if not len(doc):
            raise ValueError("PDF không có trang nào.")
        total = len(doc)
        count = total if limit is None else min(total, max(1, limit))
        for index in range(count):
            yield index + 1, total, doc[index].get_pixmap(dpi=dpi)


def render_slide_page(source, page_number, *, dpi=120):
    """Return one PDF page as PNG bytes using one-based PDF numbering."""
    with _open_slides(source) as doc:
        if doc.needs_pass:
            raise ValueError("PDF có mật khẩu. Hãy tải bản đã mở khóa.")
        if not 1 <= page_number <= len(doc):
            raise ValueError(f"PDF không có trang {page_number}.")
        return doc[page_number - 1].get_pixmap(dpi=dpi).tobytes("png")


def extract_image_from_slides(slide_path, custom_image_num=0, set_custom_num=False, dpi=200):
    """Save slide images and return their paths in PDF order."""
    deck = Path(slide_path).stem
    output_path = Path(build_output_dir(slide_deck=deck))
    limit = custom_image_num if set_custom_num else None
    images_path = []
    for page_number, _, pixmap in iter_slide_images(slide_path, dpi=dpi, limit=limit):
        save_path = output_path / f"{deck}_p{page_number:03d}.png"
        pixmap.save(str(save_path))
        images_path.append(str(save_path))
    return images_path
