# CO3101 B1 · Truy hồi trang slide

Mã nguồn tích hợp cho Nhóm 03. Lộc chuẩn bị baseline và đánh giá, Trâm phụ trách nhánh thị giác, Thiên Bảo phụ trách dữ liệu, chỉ mục và API theo phân công đề tài. Bản tích hợp này được xây từ notebook đã cung cấp và yêu cầu của đề, có trợ giúp viết code từ ChatGPT. Code mới cho API, quản lý cache và web cần được nhóm rà soát trước khi nộp.

Ứng dụng trả top k trang nguồn. Đầu ra gồm mã trang và điểm truy hồi. Phần chấm điểm sử dụng nhãn trang đáp án. Tên cột câu hỏi `question_vi` được giữ tương thích với CSV cũ và vẫn nhận được câu hỏi tiếng Anh.

## Cài đặt và chạy web trên máy

Dùng **Python 3.12** để tái lập môi trường đã kiểm tra. Dự án khai báo hỗ trợ Python 3.10 đến 3.13 trong `pyproject.toml`. Python 3.14 không tương thích với các phiên bản thư viện mô hình đang ghim, trong đó có `torch==2.6.0`.

`requirements.txt` cài gói dự án cùng các nhóm thư viện web/API, E5, colSmol, benchmark nội bộ, Drive và kiểm thử. Phiên bản các gói được khai báo tập trung trong `pyproject.toml`. Pip kiểm tra phiên bản Python của dự án trước khi giải quyết các thư viện mô hình.

### Cài Python và Tesseract

Trên macOS, chạy:

```bash
brew install python@3.12 tesseract tesseract-lang
python3.12 --version
tesseract --list-langs
```

Kết quả cần có Python 3.12.x và cả hai gói OCR `eng`, `vie`.

Trên Ubuntu hoặc Debian, chuẩn bị Python 3.12 cùng mô-đun `venv` bằng trình quản lý gói phù hợp với phiên bản hệ điều hành, sau đó cài Tesseract:

```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-eng tesseract-ocr-vie
```

### Tạo môi trường và cài thư viện

Thực hiện các lệnh từ thư mục gốc repo, nơi có `README.md`, `requirements.txt` và `pyproject.toml`.

Nếu terminal đang kích hoạt môi trường cũ, chẳng hạn hiện `(.venv)`, chạy `deactivate` trước. Thư mục môi trường dùng trong các lệnh dưới đây là `venv/`.

```bash
python3.12 -m venv venv
venv/bin/python --version
```

Nếu `venv/` đã tồn tại và lệnh trên vẫn in Python 3.14, đổi tên thư mục môi trường cũ sang một tên khác rồi tạo lại bằng `python3.12 -m venv venv`.

Khối lệnh sau kiểm tra đúng Python 3.12 trước khi cài. Dấu `&&` dừng các lệnh tiếp theo nếu có bước thất bại.

```bash
venv/bin/python -c 'import sys; print(sys.executable); assert sys.version_info[:2] == (3, 12), "Hãy tạo lại venv bằng Python 3.12."' &&
venv/bin/python -m pip install --upgrade pip &&
venv/bin/python -m pip install -r requirements.txt &&
venv/bin/python -m pip check
```

`pip check` thành công sẽ in `No broken requirements found.` Trong VS Code, chọn Python interpreter tại `venv/bin/python` của repo.

### Khởi động web

```bash
venv/bin/python -m uvicorn b1.api:app --host 127.0.0.1 --port 8000
```

Mở [http://127.0.0.1:8000](http://127.0.0.1:8000). FE viết bằng HTML, CSS và JavaScript trong `App/`. FastAPI phục vụ giao diện và các API trong cùng tiến trình. Mã xử lý dùng chung nằm trong `src/b1/`.

Ở những lần mở terminal sau, chạy lại lệnh khởi động trên. Lệnh dùng trực tiếp Python trong `venv/`. Bấm `Ctrl+C` ở terminal để dừng máy chủ.

Nếu gặp lỗi cài đặt:

- **Báo Python 3.14 hoặc thiếu torch 2.6.0 phù hợp**. Kiểm tra `venv/bin/python --version`, tạo lại môi trường Python 3.12 rồi cài lại.
- **Báo thiếu b1 hoặc uvicorn**. Chạy lại `venv/bin/python -m pip install -r requirements.txt` từ thư mục gốc và đọc lỗi cài đặt nếu có.
- **OCR báo thiếu Tesseract hoặc vie/eng**. Kiểm tra `tesseract --list-langs` và cài gói ngôn ngữ tương ứng.
- **Cổng 8000 đang được dùng**. Dừng phiên web cũ bằng `Ctrl+C` hoặc chạy với `--port 8001`, sau đó mở địa chỉ với cổng tương ứng.

Web có hai mục.

- **Kết quả thực nghiệm** mở sẵn W5 và Q010, có bảng chỉ số, biểu đồ và ảnh trang. Chọn W4 để xem DocVQA. Khi có ba JSON DocVQA trong outputs/, W4 cho chọn đủ 500 câu và xem top 5 của ba phương pháp. Lượt **Tổng kết đã xác nhận** dùng số liệu nhóm đã cung cấp và ví dụ Q010 từ notebook W6. Khi có các tệp kiểm tra lại ở `outputs/`, chọn **Chạy lại trong repo** để tra cứu đủ 120 câu. Hai lượt có số BM25 khác nhau và được ghi rõ nguồn.
- **Hỏi đáp tài liệu** nhận PDF tối đa 50 MiB. Chọn ngôn ngữ và chế độ **So sánh các phương pháp**, rồi bấm **Tạo chỉ mục**. Web tạo chỉ mục lần lượt cho các phương pháp sẵn sàng trên cùng PDF và dùng chung cache OCR cho BM25/E5. Nhập một câu hỏi để xem top 5 của từng phương pháp cạnh nhau và chọn trang xem ảnh. Có thể chọn riêng BM25, E5 hoặc colSmol. PDF dưới năm trang trả đúng số trang thực tế. Đổi PDF, mã tài liệu hoặc cấu hình sẽ yêu cầu tạo lại chỉ mục tương ứng.
- Phần **Đánh giá bằng bộ câu hỏi có nhãn** nhận CSV `question_id,question_vi,page_id` và chấm các phương pháp đã tạo được chỉ mục bằng cùng bộ nhãn. Kết quả có bảng và biểu đồ nDCG@5, Recall@5, số câu đúng top 5. Báo cáo JSON nhiều phương pháp có `comparison`, `runs` và `unavailable_methods`. Với một phương pháp, file tải về giữ định dạng `summary` và `per_query`. Khi đổi CSV, kết quả đánh giá cũ được xóa khỏi giao diện.

Chọn mã tài liệu `FSKN_09` khi dùng nhãn `FSKN_09_p001` đến `FSKN_09_p041`. Mặc định tài liệu mới dùng mã `document`. Nhãn tham chiếu trang ngoài PDF được báo lỗi trước khi chấm.

Ảnh FSKN được đọc từ `data/slides.pdf` trên máy vận hành. Kết quả chi tiết lấy từ `outputs/w5_bm25_check1.json`, `outputs/w5_e5_colab_ocr_check1.json` và `outputs/colsmol_vietnamese_results.json`. File colSmol là kết quả W5 đã lưu. Danh mục nằm trong `src/b1/experiments.py`. PDF, nhãn, OCR và kết quả chi tiết cục bộ được Git bỏ qua. Bản clone chỉ có số liệu tổng hợp và Q010 vẫn mở được giao diện, đồng thời hiển thị thông báo khi thiếu ảnh hoặc kết quả chi tiết.

W4 đọc `outputs/bm25_docvqa_results.json`, `outputs/e5_docvqa_results.json` và `outputs/colsmol_docvqa_results.json`. File colSmol W4 có mã câu, nhãn và top 5, phần nội dung câu hỏi được ghép từ JSON BM25/E5 theo cùng question_id. Bộ nạp kiểm tra khớp nhãn và tính lại điểm tổng hợp để đối chiếu. Việc ghép diễn ra trong bộ nhớ khi đọc, các file kết quả gốc được giữ nguyên. Khi thêm JSON vào danh mục, tải lại trang sau khi khởi động lại BE nếu có thay đổi mã nguồn.

### Ảnh trang DocVQA cho W4

Tải file `test-00000-of-00001.parquet` từ [dataset DocVQA](https://huggingface.co/datasets/vidore/docvqa_test_subsampled/tree/main/data) vào `data/`, rồi chạy từ thư mục gốc:

```bash
venv/bin/python -m b1.docvqa_images data/test-00000-of-00001.parquet
```

Lệnh đọc dữ liệu ảnh nhúng trong Parquet, xuất PNG theo `image_filename`, ví dụ `data/docvqa_images/rnbx0223.png`, và ghi danh sách vào `manifest.json`. Web tự đọc ảnh cùng mã trang khi mở câu hỏi W4. Cột `page` của DocVQA là số trang trong tài liệu gốc, còn mã trong JSON truy hồi khớp `image_filename`.

Nếu máy chủ đang chạy khi thay đổi mã nguồn, dừng bằng Ctrl+C và chạy lại lệnh khởi động web, sau đó tải lại trang. Chọn W4, chọn mã câu rồi bấm một trang trong top 5 để xem ảnh. Parquet và ảnh đã xuất được Git bỏ qua.

Giao diện bật phương pháp theo thư viện và phần cứng của máy chạy BE. Khi có ít nhất hai phương pháp sẵn sàng, chế độ so sánh được chọn mặc định. Các điểm truy hồi có thang riêng theo phương pháp. nDCG@5 và Recall@5 được tính khi người dùng cung cấp nhãn trang đúng. BM25 cần Tesseract. E5 cần nhóm thư viện text và trọng số đa ngôn ngữ. colSmol trên web yêu cầu CUDA và nhóm thư viện visual. Công việc xử lý PDF chạy nền, một tài liệu tại một thời điểm, phù hợp demo cục bộ. Trạng thái công việc nằm trong RAM, các chỉ mục và ảnh trang được lưu trong `.b1/`. Khi khởi động lại máy chủ, bấm tạo chỉ mục để nạp lại từ cache.

Google Drive vẫn có lệnh Python để lấy PDF bằng OAuth. Cài `venv/bin/python -m pip install -e ".[drive]"` và xem `venv/bin/python -m b1.drive --help`. Web mới nhận tệp từ máy. Có thể tải PDF từ Drive về máy rồi dùng nút tải lên.

## Các bước tự kiểm tra web

Chạy máy chủ từ thư mục gốc rồi mở http://127.0.0.1:8000.

1. **W5 và Q010**. Vào Kết quả thực nghiệm. Bảng hiện BM25 0.8028 / 0.8917, E5 0.8899 / 0.9750, colSmol 0.5215 / 0.6417. Q010 chọn sẵn, trang 7 được đánh dấu đúng. Bấm hạng 1 của colSmol để mở trang 17.
2. **W4**. Chuyển W4, xác nhận 500 câu / 500 trang và số câu đúng top 5 lần lượt BM25 169/500, E5 125/500, colSmol 298/500. Khi có JSON chi tiết, chọn mã câu để xem nội dung, trang đúng và top 5 của ba phương pháp. Khi đã trích ảnh DocVQA, bấm vào một trang trong top 5 để xem nội dung. Khi thiếu cả ba JSON, giao diện dùng bảng tổng hợp đã xác nhận.
3. **Lượt chạy lại**. Vào W5, chọn Chạy lại trong repo. Khi có đủ ba tệp kết quả cục bộ, danh sách có 120 câu và ba phương pháp BM25/E5/colSmol. Số BM25 ở lượt này khác tổng kết lịch sử. colSmol dùng JSON kết quả W5 đã lưu.
4. **PDF mới**. Vào Hỏi đáp tài liệu, tải PDF, chọn đúng vie hoặc eng và BM25, bấm Tạo chỉ mục. Chờ thông báo sẵn sàng với đúng số trang.
5. **Truy hồi**. Nhập câu hỏi có thông tin trên một trang biết trước. Kết quả gồm tối đa năm trang, có điểm và ảnh xem trước khi bấm. Thử thêm câu hỏi khác trên cùng tài liệu.
6. **Đổi đầu vào**. Đổi PDF hoặc ngôn ngữ. Chỉ mục chuyển về trạng thái chưa sẵn sàng, nút Tìm trang được khóa đến khi tạo lại chỉ mục.
7. **Đánh giá CSV**. Sau khi tạo chỉ mục, mở Đánh giá bằng bộ câu hỏi có nhãn. Tải CSV đúng mẫu trong examples/labels_template.csv với mã trang khớp tài liệu. Chạy đánh giá và tải JSON. Đổi CSV rồi kiểm tra kết quả cũ đã được xóa. Nhãn ngoài phạm vi phải hiện thông báo lỗi.
8. **Đầu vào lỗi**. Tải tệp hỏng đổi đuôi thành PDF, xác nhận thông báo dễ hiểu và có thể tải lại PDF hợp lệ.
9. **So sánh trực tiếp**. Chọn So sánh các phương pháp, tạo lại chỉ mục và hỏi một câu. Mỗi phương pháp có một cột top 5. Trên Mac, BM25 và E5 chạy khi đủ thư viện, còn cột colSmol ghi điều kiện CUDA. Trên máy có CUDA và thư viện visual, cả ba phương pháp có thể chạy. Tải cùng CSV nhãn để xem bảng và biểu đồ so sánh. Nếu một mô hình gặp lỗi, các phương pháp đã tạo được chỉ mục vẫn cho phép truy hồi.

Trên máy hiện tại, có thể dùng data/slides.pdf với mã tài liệu FSKN_09, OCR vie và nhãn data/vietnamese_120_final_labels.csv để kiểm tra. Các tệp này là dữ liệu cục bộ.

## E5 và colSmol

Cài bằng `requirements.txt` đã bao gồm thư viện cho E5 và colSmol. Lần đầu dùng mô hình cần tải trọng số từ Hugging Face. E5 đã được kiểm tra trên CPU với trọng số cache. Xem kết quả colSmol đã lưu trên web chỉ cần các file kết quả và ảnh tương ứng.

Chạy colSmol trực tiếp trên web cần GPU NVIDIA CUDA. Trên Linux với T4, chuẩn bị một môi trường Python 3.12 riêng, sau đó cài bản PyTorch CUDA trước các thư viện của dự án:

```bash
python3.12 -m venv venv
venv/bin/python -m pip install --upgrade pip
venv/bin/python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
venv/bin/python -m pip install -r requirements.txt
venv/bin/python -m pip check
venv/bin/python -c 'import torch; print(torch.__version__); print(torch.cuda.is_available())'
```

Cần `torch.cuda.is_available()` trả `True` để dùng CUDA. Kiểm tra môi trường Colab đang cấp Python tương thích trước khi cài.

Mô hình là `vidore/colSmol-500M`, lớp ColIdefics3 và ColIdefics3Processor. CUDA dùng FP16 và eager, mã hóa từng ảnh. CPU dùng FP32 và có thể rất chậm. Giữ kích thước ảnh theo processor mặc định để bám cấu hình notebook W5. Tham số revision trong CLI cho phép ghi rõ model commit dùng để tái lập.

Các phiên bản mô hình giữ theo cấu hình của đồ án, gồm `torch==2.6.0`, `transformers==4.50.3` và `colpali-engine==0.3.9`. PEFT dùng `0.14.0` để đáp ứng ràng buộc `>=0.14,<0.15` của colpali-engine. Phép cài đặt trên macOS Python 3.12 đã được kiểm tra. Môi trường CUDA cần kiểm chứng riêng theo `docs/VALIDATION.md`.

Để dùng các lệnh `python` và `b1` ngắn trong phần CLI bên dưới, kích hoạt môi trường:

```bash
source venv/bin/activate
python --version
```

## CLI

Tạo PDF tổng hợp tự sinh để thử chức năng:
```bash
python scripts/make_demo.py
b1 index data/demo/demo.pdf --language eng --method bm25
```
Lệnh in `index_id`. Dùng giá trị thực đó cho các lệnh tiếp theo:
```bash
b1 search INDEX_ID "telescope"
b1 evaluate INDEX_ID data/demo/labels.csv --dataset synthetic_demo --out outputs/demo_results.json
```

Để chạy slide FSKN và khớp mã nhãn W5:
```bash
b1 index /path/slides.pdf --document-id FSKN_09 --language vie --method bm25
b1 index /path/slides.pdf --document-id FSKN_09 --language vie --method e5 --device cpu
b1 index /path/slides.pdf --document-id FSKN_09 --method colsmol --device cuda:0
```

Dùng file nhãn `vietnamese_120_final_labels.csv` với từng index_id để chạy evaluate và đặt tên kết quả mới. CLI từ chối file đầu ra đã tồn tại.

```bash
b1 compare outputs/bm25.json outputs/e5.json outputs/colsmol.json --out outputs/comparison.csv
b1 agreement /path/120_question_Tram.csv /path/120_question_Loc.csv --out outputs/agreement.json
```

CSV nhãn cần `question_id,question_vi,page_id`. Một mã câu có nhiều dòng với các page_id khác nhau biểu diễn nhiều trang đúng, câu hỏi phải giống nhau. Số trang bắt đầu từ 1 gồm bìa. Hai file gán nhãn dùng `page_Tram` và `page_Loc`.

## API

```bash
venv/bin/python -m uvicorn b1.api:app --host 127.0.0.1 --port 8000
```

Mở `http://127.0.0.1:8000/docs`.
- POST /indexes nhận PDF và các trường method, language, document_id, device. Lệnh trả index_id và cấu hình.
- POST /search nhận JSON gồm index_id, query và k.
- POST /evaluate/{index_id} nhận CSV nhãn và dataset.
- GET /health kiểm tra dịch vụ.

API xử lý đồng bộ và dùng khóa trong mỗi tiến trình. Một worker phù hợp bản demo nhỏ. Tạo chỉ mục hoặc tải mô hình có thể giữ kết nối lâu. API và web dành cho chạy cục bộ, chưa có xác thực hay hàng đợi cho triển khai nhiều người dùng.

## Mã nguồn

- src/b1/data.py — trích PDF, OCR và nhãn
- src/b1/retrievers.py — BM25, E5, colSmol cùng hợp đồng Hit(page_id, score)
- src/b1/pipeline.py — cache, cấu hình và phép đo
- src/b1/metrics.py và evaluation.py — chỉ số, chấm điểm và so sánh
- src/b1/benchmark.py — chạy DocVQA bằng bộ chấm nội bộ
- src/b1/api.py, cli.py, drive.py — các đầu vào sử dụng
- App/index.html, styles.css và app.js — giao diện web
- src/b1/web.py và experiments.py — API giao diện và danh mục thực nghiệm
- notebooks/B1_Workflow.ipynb — demo gọi src từ Colab
- tests/ — kiểm thử

## Kết quả, dữ liệu và ViDoRe

Số liệu lịch sử nằm trong examples/reference_results.json và chỉ là số liệu tổng hợp do nhóm báo cáo. File JSON từng câu thật phải được cung cấp riêng. Điểm vừa chạy được lưu riêng để đối chiếu với lịch sử.

Chạy DocVQA nội bộ:
```bash
python -m pip install -e ".[benchmark]"
python -m b1.benchmark --method bm25 --dataset-revision DATASET_COMMIT_SHA --out outputs/docvqa_bm25.json
```
Dùng revision thật của bộ dataset trên Hugging Face. Nhánh văn bản dùng eng. Các phương pháp dùng cùng trang ứng viên và questionId. Đây là bộ chấm nội bộ của nhóm. Repo cũng có adapter cho evaluator QA chính thức v5.0.0 trong vidore_legacy.py, cần chạy và xác minh trước khi tuyên bố điểm benchmark chính thức. Xem docs/VIDORE.md.

Repo không kèm PDF người dùng, câu hỏi riêng của nhóm, trọng số hay embedding. Cache và dữ liệu chạy nằm trong .b1/. Slide của thầy chỉ dùng nội bộ. Slide công khai phải giữ thông tin nguồn và giấy phép. Bộ slide FSKN đã dùng có ghi CC BY-SA 3.0, hãy giữ phần ghi công nếu nhóm chia sẻ slide hoặc nội dung phái sinh. Code này chưa gán giấy phép mã nguồn thay nhóm.

## Đo hiệu năng

Mỗi lần build ghi môi trường, GPU nếu có, thời gian và trạng thái cache. Cache khóa theo nội dung PDF, mã tài liệu, DPI, phương pháp, OCR, model revision, thiết bị và phiên bản gói. Lần mở cache ghi load_measurement, giữ build_measurement ban đầu.

- load_or_build_seconds gồm OCR khi cần, tải/nạp mô hình, tạo vector và ghi đĩa. Với cache_hit=true, đây là thời gian nạp lại. Để đo cold build, dùng thư mục --root mới.
- vector_payload_bytes tính từ số phần tử × số byte thực tế của E5/colSmol. Có số token/vector từng trang của colSmol.
- stored_bytes là dung lượng artifact truy hồi lưu đĩa. BM25 lưu văn bản OCR và tái dựng chỉ mục trong RAM khi nạp, do đó số này phản ánh biểu diễn lưu bền chứ chưa đo RAM của chỉ mục BM25.
- per_1000_pages là phép chuẩn hóa từ tập đang chạy.
- Độ trễ có warmup và đồng bộ CUDA, không bao gồm HTTP hay render UI.
- peak_allocated_vram_bytes là VRAM PyTorch tối đa trong đoạn dựng/nạp chỉ mục, không phải toàn bộ VRAM của hệ thống. Lưu thêm nvidia-smi khi chạy GPU.
- Chỉ so sánh thời gian giữa các phương pháp trên cùng máy/runtime và quy tắc warm/cold đã ghi.

## Kiểm thử và tình trạng xác minh

```bash
python -m unittest discover -s tests -v
```

Ba kiểm thử theo đề có trong tests/test_core.py. Kiểm thử định dạng gọi trực tiếp search của BM25, E5 và colSmol, với encoder/processor của hai nhánh neural được giả lập. API được kiểm tra upload → OCR eng → BM25 → evaluate trên PDF tự sinh.

Lượt kiểm tra web mới có OCR vie/eng và thử E5 với trọng số cache trên CPU. colSmol CUDA, DocVQA thật, adapter ViDoRe v5 và OAuth Drive cần xác minh trên môi trường tương ứng. Xem docs/VALIDATION.md để biết phạm vi đã kiểm tra.

Nếu để model revision mặc định, cache được giữ theo tên mô hình. Khi muốn thay trọng số upstream, truyền model revision cụ thể hoặc dùng thư mục cache mới.
