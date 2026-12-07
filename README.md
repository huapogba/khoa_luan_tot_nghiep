# Video Retrieval Datasets

Repository này tập hợp ba bộ dữ liệu video dùng cho thử nghiệm truy xuất video
theo văn bản, cùng pipeline xây dựng một bộ dữ liệu video tiếng Việt mới. Mỗi
bộ dữ liệu có cấu trúc annotation và quy trình xử lý riêng; xem README trong
từng thư mục trước khi chạy script.

## Các thư mục dữ liệu

| Thư mục | Nội dung | Hướng dẫn chi tiết |
|---|---|---|
| [`multivent_base_data/`](multivent_base_data/) | MultiVENT đa ngôn ngữ; metadata CSV/JSON, video và pipeline video embedding, OCR, audio, evaluation. | [README](multivent_base_data/README.md) |
| [`MSVD_data/`](MSVD_data/) | MSVD; các split train/validation/test, video, pipeline xử lý và đánh giá Qwen3-VL cùng các baseline. | [README](MSVD_data/README.md) |
| [`TextVR_data/`](TextVR_data/) | TextVR; annotation train/test, video, OCR sidecar và pipeline video embedding, OCR, audio, evaluation. | [README](TextVR_data/README.md) |
| [`dataset_build/`](dataset_build/) | Pipeline chuẩn bị dữ liệu video tiếng Việt: lọc nguồn, tải video, cắt clip, tạo ASR/OCR, truy vấn, index và đánh giá. | [README](dataset_build/README.md) |

Ba thư mục đầu là các dataset riêng biệt. `dataset_build` là pipeline xây dựng
dữ liệu, không phải một trong ba benchmark trên. Không dùng annotation, index
hoặc metadata của dataset này thay cho dataset khác.

## Bắt đầu

- Dùng PowerShell và chạy các lệnh theo hướng dẫn trong README của dataset hoặc
  pipeline tương ứng.
- Từ repository root, các đường dẫn ví dụ dùng tên thư mục tương đối như
  `MSVD_data\...` hoặc `dataset_build\...`.
- Tải/cài dependency theo đúng `requirements.txt` của từng phần. Cài PyTorch
  phù hợp với CUDA/GPU của máy trước khi chạy các pipeline cần GPU.
- Các bước OCR có thể cần Docker và cấu hình GPU; ASR, embedding và reranking
  cũng có thể yêu cầu GPU, dung lượng VRAM và model checkpoint đáng kể. Xem
  hướng dẫn từng thư mục để biết bước nào hỗ trợ CPU.
- Chạy thử với giới hạn số mẫu (ví dụ `--limit`) trước khi xử lý toàn bộ dữ
  liệu.

## Luồng xử lý khái quát

Tùy dataset, quy trình thường gồm:

1. Tải hoặc chuẩn bị video và annotation.
2. Tạo video embedding và FAISS index.
3. Tùy chọn trích xuất OCR và transcript audio.
4. Chạy evaluation retrieval và xem kết quả trong file JSON tương ứng.

Tên lệnh, vị trí file đầu vào/đầu ra và tùy chọn khác nhau giữa các pipeline;
hãy ưu tiên README riêng thay vì giả định chúng dùng chung một cấu hình.

## Dữ liệu và quyền sử dụng

Video, annotation, OCR và các tài nguyên tải về có thể chịu điều khoản cấp
phép riêng của nguồn gốc. Kiểm tra giấy phép và điều kiện sử dụng trước khi
tải, chia sẻ hoặc phân phối lại. Các video, model checkpoint, index và kết quả
được sinh ra có thể nằm ngoài Git hoặc bị loại khỏi version control; cần tải
hoặc tạo lại theo hướng dẫn của từng thư mục.
