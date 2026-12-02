# CO3101 – Slide Question Answering

## Overview

A group research project on question answering over presentation slides, where answers should be grounded in the correct slide page.

The project compares two retrieval approaches:

- **Vision-based retrieval:** retrieving relevant pages directly from slide images using ColSmol-500M.
- **OCR-based retrieval:** extracting slide text using Tesseract OCR (`vie`) and retrieving relevant content with BM25 and text embeddings.

## Project Structure

```text
.
├── App/          # Local Streamlit demo
├── src/          # Reusable source code
├── test/         # Automated tests
├── notebooks/    # Demonstration notebook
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

## Web demo cục bộ

Web có hai màn hình. **Kết quả thực nghiệm** mở sẵn W5 với bảng so sánh và ví dụ Q010. Chọn W4 để xem DocVQA trên một bảng riêng. **Truy hồi trên PDF** chạy Tesseract + BM25 và mở ảnh trang ngay trong trình duyệt.

### Cài đặt và chạy

Dùng Python 3.12. Trên macOS, cài Tesseract và gói ngôn ngữ tiếng Việt bằng Homebrew.

```sh
brew install tesseract tesseract-lang
tesseract --list-langs
```

Trên Ubuntu hoặc Debian, dùng `sudo apt install tesseract-ocr tesseract-ocr-eng tesseract-ocr-vie`. Kiểm tra danh sách có cả `eng` và `vie`.

Từ thư mục gốc của repo, chạy:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r App/requirements.txt
cd App
../.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

Mở [http://127.0.0.1:8501](http://127.0.0.1:8501).

### Demo nhanh

1. Mở **Kết quả thực nghiệm**, chọn **W5** và xem **Q010** trong phần **Tra cứu theo câu hỏi**. BM25 và E5 đưa trang 7 lên hạng 1. colSmol đưa trang 17 lên hạng 1 và bỏ sót trang 7 trong top 5.
2. Mở **Truy hồi trên PDF**, chọn PDF và ngôn ngữ OCR rồi bấm **Tạo chỉ mục**. Nhập câu hỏi và bấm **Truy hồi**. Chọn một trang trong kết quả để xem ảnh. Chỉ mục chỉ dùng cho PDF và ngôn ngữ đang chọn trong phiên.
3. Nếu có CSV câu hỏi kèm nhãn, mở **Đánh giá bằng CSV có nhãn** rồi bấm **Chạy đánh giá**.

### Tệp đầu vào

| Tệp | Định dạng |
|---|---|
| JSON kết quả chi tiết W5 | Đối tượng có `summary` và `per_query`. Mỗi truy vấn dùng `question_id`, `query`, `relevant_pages` và `top5`. Trong `summary`, dùng `method`, `dataset`, `pages`, `questions`, `ndcg_at_5` và `recall_at_5` khi có. |
| JSON chi tiết W4 | Hỗ trợ dạng danh sách `question_id` và `top5` do notebook colSmol W4 xuất, cùng định dạng `summary` và `per_query` nêu trên. Tệp top 5 riêng thiếu nhãn hoặc câu hỏi sẽ hiện phần dữ liệu có sẵn. |
| CSV tổng hợp | UTF-8, có thể có BOM. Dùng `method,ndcg_at_5,recall_at_5,correct_top5,questions`, với `correct_top5` là số nguyên. Chọn W4 hoặc W5 trước khi tải. |
| PDF hoặc ảnh xem trước | W5 có thể dùng PDF FSKN 09 với trang 1 là bìa, hoặc ảnh có tên trùng mã trang như `FSKN_09_p007.png`. W4 dùng ảnh có tên trùng mã tài liệu DocVQA. |
| CSV chấm PDF mới | Dùng `question_vi,pdf_page`, có thể thêm `question_id` và `page_id`. `pdf_page` là số trang tính từ 1. Khi có cả hai cột trang, chúng phải chỉ cùng một trang. |

Bảng mẫu W5 dùng số liệu tổng kết W6 đã xác nhận. Ô chạy E5 lưu trong notebook W6 có kết quả khác với phần tổng kết, nên khi đối chiếu từng câu với bảng tổng hợp, hãy tải các tệp từ cùng một lượt chạy. Kết quả DocVQA mẫu được chấm bằng mã nhóm trên tập con `vidore/docvqa_test_subsampled`. Nhóm vẫn cần xác nhận quy trình đánh giá ViDoRe theo phiếu đề tài.

### Kiểm thử và phần mở rộng

Từ thư mục gốc, chạy `.venv/bin/python -m unittest discover -s test -v`. Bộ kiểm thử đối chiếu nDCG@5 với kết quả tính tay, kiểm tra thứ tự ảnh bằng PDF ba trang tự tạo và so định dạng kết quả BM25 với bản xuất colSmol. Notebook `notebooks/Slide_QA_Demo.ipynb` gọi lại các hàm trong `src/`.

E5 và colSmol được xem qua các tệp kết quả. Chạy trực tiếp hai mô hình cần cấu hình thêm môi trường. Với colSmol trên GPU T4, dùng FP16 và `attn_implementation="eager"`.

Nếu dữ liệu nằm trên Drive, tải tệp về máy rồi dùng nút tải lên trong web. Google Picker và OAuth là phần tích hợp sau. Chỉ đưa dữ liệu được phép chia sẻ vào kho mã.
