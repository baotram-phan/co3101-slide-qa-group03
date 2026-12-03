# Tình trạng kiểm tra bản tích hợp

Ngày kiểm tra 02/12/2026. Web mới dùng HTML/CSS/JavaScript và FastAPI, chạy cục bộ trên macOS với Python 3.12. Môi trường có PyTorch 2.6.0 và Tesseract vie/eng. GPU CUDA chưa có trên máy này.

## Bổ sung cho web FE và BE

- 17 kiểm thử unittest đạt. Các kiểm thử mới bao gồm danh mục W4/W5, Q010, xử lý PDF nền, API ảnh trang, tìm nhiều câu trên cùng chỉ mục, chấm nhãn và thử lại sau lỗi OCR.
- Safari đã hiển thị bảng W4/W5 và ảnh trang 7/17 của Q010.
- Trên Safari, tải PDF ba trang tiếng Việt tự tạo, chạy OCR vie và BM25, hỏi về nội dung trang 2, nhận trang 2 hạng 1 và đúng ba trang kết quả.
- E5 với trọng số cache thật trên CPU đã tìm đúng trang cho truy vấn mẫu.
- Bộ kiểm thử API có đánh giá CSV. Checklist kiểm tra thao tác CSV trên giao diện nằm trong README.
- colSmol CUDA và OAuth cần môi trường tương ứng. Giao diện hiện nhận PDF tải từ máy.

Phần dưới ghi lại phạm vi kiểm tra bản tích hợp trước khi thay giao diện.

## Đã chạy thành công

- 13 kiểm thử unittest. Có tính nDCG/Recall theo tay, nhiều nhãn đúng, phát hiện trang lặp, PDF ba màu đúng số lượng và thứ tự, cache PDF, tokenizer và BM25, schema của ba phương pháp, đọc nhãn, kappa, đánh giá và đối chiếu bảng, tạo/nạp lại chỉ mục.
- Kiểm thử hợp đồng search của E5/colSmol giả lập model/processor. Các hàm search thực trong repo được gọi. Độ đúng của encoder và trọng số phải kiểm tra riêng.
- API qua FastAPI TestClient. Upload PDF tự sinh → Tesseract eng → BM25 → truy hồi → chấm CSV đạt điểm 1.0 trên dữ liệu tổng hợp.
- CLI trong tiến trình riêng. index → search → evaluate → compare.
- Streamlit AppTest. Màn hình số liệu W4/W5; tải PDF mẫu → OCR eng → BM25 → truy hồi ảnh; đánh giá CSV và tạo nút tải kết quả.
- Kiểm tra cú pháp Python, pyproject.toml và các ô Python notebook.

AppTest kiểm tra vận hành script Streamlit, chưa thay cho việc kiểm tra giao diện thủ công trên trình duyệt. Số liệu mẫu tổng hợp được chép từ kết quả nhóm đã báo cáo, không phải số đo mới từ repo này.

## Cần xác minh ở máy nhóm

- OCR vie với gói Tesseract tiếng Việt.
- E5 với trọng số thật và tái lập số liệu trên 41 trang / 120 câu.
- colSmol FP16 trên T4, trọng số, VRAM và cache vector thật.
- DocVQA với revision thật và đủ 500 câu.
- Adapter evaluator ViDoRe v5 cùng dependency thực. Đã kiểm tra chữ ký lớp/hàm bằng wheel v5.0.0, chưa chạy evaluator với tập dữ liệu.
- Google Drive với OAuth client và tài khoản thật.
- Các phép đo W8 trên cùng runtime và điều kiện khởi động đã ghi.
- Repo GitHub của nhóm chưa được cung cấp, nên chưa kiểm tra tích hợp hoặc push vào remote.

## Phạm vi đầu ra

Đầu ra chạy mới lưu tách biệt số liệu lịch sử. BM25 tái dựng chỉ mục RAM từ văn bản OCR lưu bền. Dung lượng stored_bytes không đại diện RAM của BM25. Phần neural có vector_payload_bytes để tính số byte vector thực tế. Độ trễ mới phản ánh hàm truy hồi trong tiến trình.

Ứng dụng phục vụ truy hồi trang và đánh giá cấp trang. Phần sinh câu trả lời tự nhiên và đo độ đúng câu trả lời chưa được triển khai. Web/API hiện là demo cục bộ một người vận hành.
