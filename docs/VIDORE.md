# Cách đánh giá ViDoRe

Các điểm W4 hiện có xuất phát từ bộ chấm nội bộ trên vidore/docvqa_test_subsampled, test, 500 câu và 500 trang. Mỗi câu có tập trang đúng và được chấm độ liên quan nhị phân bằng nDCG@5, Recall@5. Dữ liệu mới tải qua benchmark.py được ghi revision.

Phiếu yêu cầu chọn CLI legacy vidore-benchmark==5.* hoặc kế thừa BasePipeline của luồng mới. Bản repo có bộ chạy nội bộ và adapter vidore_legacy.py cho evaluator QA v5.0.0 của cả ba nhánh. Adapter đã đối chiếu chữ ký với mã gói v5.0.0, chưa chạy với toàn bộ dependency và dữ liệu thật. Không ghi đã hoàn thành yêu cầu này trước khi chạy thực tế.

Tài liệu v5 cho thấy evaluate-retriever nhận model-class, model-name, dataset-name, dataset-format và split. Cần xác nhận model-class colSmol có trong phiên bản được chọn. Adapter BM25/E5 của nhóm dùng OCR tự chạy, cần bảo đảm cùng corpus và qrels khi ghép evaluator chính thức. ViDoRe v1 có gộp truy vấn trùng văn bản, còn benchmark.py giữ questionId, do đó có thể cho kết quả khác.

https://pypi.org/project/vidore-benchmark/5.0.0/

Giữ môi trường benchmark chính thức tách khỏi môi trường ứng dụng. Lưu lệnh đầy đủ, package lock, revision dataset/model, quy tắc gộp truy vấn, cấu hình OCR, số trang/câu và kết quả. Đây là công việc xác minh còn lại của nhóm.

## Adapter đã viết cho evaluator QA v5

Tạo môi trường riêng và cài các extras cần thiết cùng legacy. Kiểm tra dependency trước khi chạy vì gói v5 đã cũ.

```bash
pip install -e ".[text,visual,legacy]"
pip check
python -m b1.vidore_legacy --method bm25 --dataset-revision DATASET_COMMIT_SHA --out outputs/official_bm25.json
python -m b1.vidore_legacy --method e5 --dataset-revision DATASET_COMMIT_SHA --out outputs/official_e5.json
python -m b1.vidore_legacy --method colsmol --device cuda:0 --dataset-revision DATASET_COMMIT_SHA --out outputs/official_colsmol.json
```

BM25/E5 dùng cùng dataset gốc với văn bản Tesseract eng được thêm vào cột text_description. Adapter BM25 giữ rank-bm25 và tokenizer của nhóm. E5 chuẩn hóa embedding với tiền tố query/passage theo code. colSmol kế thừa logic forward và scoring của retriever chính thức, đổi phần nạp mô hình sang FP16/eager cho T4. Evaluator QA chính thức áp dụng cách gộp query của v1 và xuất metrics riêng. Chỉ báo đã chạy benchmark chính thức khi lệnh thực sự hoàn tất và có JSON đầu ra.
