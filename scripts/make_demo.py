"""Create a synthetic PDF and gold labels for an English OCR smoke test."""
from pathlib import Path

import pymupdf

output = Path("data/demo")
output.mkdir(parents=True, exist_ok=True)
with pymupdf.open() as document:
    for text in ("Astronomy telescope nebula", "Cooking recipe kitchen", "Computer network router"):
        page = document.new_page(width=500, height=200)
        page.insert_text((25, 90), text, fontsize=24)
    document.save(str(output / "demo.pdf"))
(output / "labels.csv").write_text(
    "question_id,question_vi,page_id\n"
    "Q001,telescope,document_p001\n"
    "Q002,kitchen,document_p002\n"
    "Q003,router,document_p003\n", encoding="utf-8")
print(output.resolve())
