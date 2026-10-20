# CO3101 – Slide Question Answering

## Overview

A group research project on question answering over presentation slides, where answers should be grounded in the correct slide page.

The project compares two retrieval approaches:

- **Vision-based retrieval:** retrieving relevant pages directly from slide images using ColSmol-500M.
- **OCR-based retrieval:** extracting slide text using Tesseract OCR (`vie`) and retrieving relevant content with BM25 and text embeddings.

## Project Structure

```text
.
├── src/          # Reusable source code
├── tests/        # Automated tests
├── notebooks/    # Experiments and demonstrations
├── README.md
└── .gitignore
```

## Team

**Course:** CO3101  
**Group:** 03  
**Project:** B1 – Question Answering over Presentation Slides with Page-Level Grounding

| Student ID | Member | Responsibility |
|---|---|---|
| 2411964 | Trần Xuân Lộc | OCR baseline, evaluation metrics, and pipeline comparison |
| 2352112 | Trịnh Vũ Thiên Bảo | Data pipeline, indexing, and retrieval API |
| 2413576 | Phan Võ Bảo Trâm | Vision-based retrieval, dataset preparation, and demonstration |
