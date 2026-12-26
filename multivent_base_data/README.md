# MultiVENT Base Data

Thư mục này chứa dữ liệu MultiVENT Base và các pipeline để tải video, tạo embedding, trích xuất OCR/transcript, rồi đánh giá tìm kiếm video bằng mô tả `video_description`.

Có hai nhánh embedding độc lập:

1. **Qwen3-VL-Embedding-2B**: mã hóa trực tiếp video thành vector 768 chiều, evaluator dùng nhãn `vlm`.
2. **Multilingual CLIP ViT-B/32**: mã hóa frame video bằng image encoder và mã hóa query bằng text encoder đa ngôn ngữ, vector 512 chiều, evaluator dùng nhãn `clip`.

Cả hai nhánh có thể kết hợp điểm embedding với OCR và audio. Các file index của hai nhánh có tên riêng; không dùng lẫn index, embeddings, metadata giữa hai model.

## Tình trạng dữ liệu hiện có

| Hạng mục | Số lượng / thông tin |
|---|---:|
| Record trong `multivent_base.json` | 2.396 |
| Video hiện có trong `video/` và được evaluator dùng | 1.406 |
| English | 496 |
| Korean | 496 |
| Chinese | 484 |
| Russian | 470 |
| Arabic | 450 |

Dataset có các trường chính: `video_id`, `video_URL`, `video_description`, `language`, `event_category`, `event_name`, `article_url`, `en_article_url`, `en_article_excerpt`. Ngôn ngữ trong JSON dùng các giá trị `english`, `korean`, `chinese`, `russian`, `arabic`.

Các evaluator ghép record với video qua `video_id`, loại record thiếu video khỏi candidate pool. Với dữ liệu hiện tại, cả hai nhánh đánh giá 1.406 query/candidate. Số lượng video có thể thay đổi sau khi tải thêm video và tạo lại index.

## Cấu trúc thư mục

```text
multivent_base_data/
├── multivent_base.json                 # dataset JSON
├── multivent_base.csv                  # dataset CSV
├── video/                              # video tải về
├── prepare/
│   └── download_videos.py
├── processing/
│   ├── video_processing.py             # Qwen3-VL index
│   ├── video_processing_v2.py          # multilingual CLIP index
│   ├── ocr_processing.py               # PaddleOCR
│   ├── audio_processing.py             # Faster-Whisper
│   ├── Dockerfile.ocr
│   ├── docker-compose.ocr.yml
│   ├── requirements-ocr.txt
│   └── data/                            # index và metadata xử lý
├── evaluate/
│   ├── evaluate_multivent_1K_full.py   # Qwen3-VL + OCR + audio
│   ├── evaluate_multivent_1k_full_v2.py # CLIP + OCR + audio
│   └── evaluation_multivent_1k_full_v2_results.json
├── evaluation_multivent_full_results.json # kết quả Qwen
├── image/
└── README.md
```

`video/` và `processing/data/` chứa dữ liệu sinh ra, không cần thêm thủ công vào source code. Thứ tự row của FAISS index phải khớp với thứ tự metadata tương ứng.

## Môi trường

Các script lấy đường dẫn mặc định tương đối từ vị trí của chính chúng. Hãy chạy lệnh từ thư mục `multivent_base_data` để các lệnh dưới đây dễ theo dõi.

```powershell
cd C:\Users\ADMIN\Desktop\tan\multivent_base_data
```

Cần Python 3.10 trở lên. Mỗi pipeline có dependency và phần cứng riêng:

| Pipeline | Dependency / phần cứng |
|---|---|
| Tải video | `yt-dlp`, FFmpeg |
| Qwen video embedding | PyTorch, `sentence-transformers`, `transformers>=4.57.0`, `qwen-vl-utils`, `accelerate`, OpenCV, `faiss-cpu`; GPU được khuyến nghị |
| Multilingual CLIP | PyTorch, `sentence-transformers`, Pillow, OpenCV, `faiss-cpu`, `tqdm`; GPU được khuyến nghị |
| OCR | Docker Desktop/Compose, NVIDIA GPU và Docker GPU support; image cài PaddleOCR |
| Audio | `faster-whisper`, `av`; cấu hình hiện tại yêu cầu CUDA GPU |
| Evaluation | PyTorch, `sentence-transformers`, `faiss-cpu`, NumPy |

Cài dependency cơ bản cho tải video và evaluator:

```powershell
python -m pip install yt-dlp torch sentence-transformers faiss-cpu numpy
```

FFmpeg cần có trong PATH để yt-dlp ghép audio/video khi cần. Cài thêm `opencv-python`, `Pillow`, `tqdm` cho embedding pipeline nếu môi trường chưa có.

## 1. Tải video

`prepare/download_videos.py` đọc URL từ JSON hoặc CSV, loại ID trùng, bỏ qua video đã tải và tiếp tục download còn dang dở. Mặc định đọc `multivent_base.json` và lưu vào `video/`.

```powershell
python -m pip install yt-dlp
winget install Gyan.FFmpeg
python prepare/download_videos.py --dry-run
python prepare/download_videos.py --limit 20 --delay 2
python prepare/download_videos.py
```

Nếu YouTube yêu cầu xác thực, có thể truyền cookie từ trình duyệt:

```powershell
python prepare/download_videos.py --cookies-from-browser chrome
```

Tùy chọn thường dùng:

| Tùy chọn | Ý nghĩa | Mặc định |
|---|---|---|
| `--dataset` | Dataset `.json` hoặc `.csv` | `multivent_base.json` |
| `--output-dir` | Thư mục video | `video` |
| `--limit N` | Tối đa N video trong lượt chạy; `0` nghĩa là tất cả | `0` |
| `--delay SEC` | Thời gian nghỉ giữa các video | `1` |
| `--retries N` | Số lần retry download/fragment | `10` |
| `--concurrent-fragments N` | Số fragment tải đồng thời | `4` |
| `--format` | Format selector của yt-dlp | MP4 ưu tiên |
| `--dry-run` | Chỉ liệt kê video còn thiếu | tắt |
| `--cookies-from-browser BROWSER` | Dùng cookie của Chrome/Firefox… | không dùng |

Lỗi download được ghi vào `prepare/download_failures.json`. File `.part` và file yt-dlp chưa ghép như `<id>.f136.mp4` không được xem là video hoàn chỉnh; pipeline embedding bỏ qua hậu tố format `.fNNN`.

## 2. Tạo video embedding

### Nhánh A: Qwen3-VL-Embedding-2B

Chạy:

```powershell
python -m pip install "transformers>=4.57.0" qwen-vl-utils accelerate opencv-python tqdm faiss-cpu
python processing/video_processing.py
```

Script mã hóa trực tiếp video với `Qwen/Qwen3-VL-Embedding-2B`, truncate về 768 chiều, chuẩn hóa vector và tạo `IndexFlatIP`.

| Cấu hình | Giá trị |
|---|---|
| Model | `Qwen/Qwen3-VL-Embedding-2B` |
| Chiều vector | 768 |
| Batch size | 1 video |
| Sampling | 1 fps, tối đa 48 frame/video |
| Token hình ảnh tối đa | 1.024/video |
| Thiết bị | CUDA nếu khả dụng, nếu không dùng CPU |

Đầu ra:

- `processing/data/index_multivent.faiss`
- `processing/data/metadata_multivent.json`

Evaluator Qwen tái tạo vector từ FAISS index; không có file `.npy` riêng cho nhánh này. Video không đọc/encode được sẽ bị bỏ qua; metadata chỉ ghi các video thành công.

### Nhánh B: multilingual CLIP ViT-B/32

Chạy:

```powershell
python processing/video_processing_v2.py
```

Script lấy mẫu frame đồng đều (1 fps, tối đa 48 frame/video), encode frame bằng image model, lấy trung bình các embedding đã chuẩn hóa rồi chuẩn hóa vector video lần nữa. Query phải dùng text model tương ứng để giữ chung không gian vector.

| Vai trò | Model |
|---|---|
| Text/query encoder | `sentence-transformers/clip-ViT-B-32-multilingual-v1` |
| Image/frame encoder | `sentence-transformers/clip-ViT-B-32` |
| Chiều vector hiện tại | 512 |
| Batch frame | 8 |

Đầu ra mặc định trong `processing/data/`:

- `index_multivent_clip_vit_b32_multilingual.faiss`
- `embeddings_multivent_clip_vit_b32_multilingual.npy`
- `metadata_multivent_clip_vit_b32_multilingual.json`

Có thể chỉ định input/output khác hoặc giới hạn số video:

```powershell
python processing/video_processing_v2.py --limit 20
python processing/video_processing_v2.py --videos-dir .\video --out-dir .\processing\data
```

Ba file index, embeddings và metadata phải cùng được tạo từ một lượt xử lý và có cùng thứ tự row. Evaluator v2 kiểm tra số row/chiều vector giữa các file trước khi chạy.

## 3. Nhận diện chữ bằng OCR

`processing/ocr_processing.py` đọc video trong `video/`, lấy tối đa 4 frame cách đều, rồi chạy PaddleOCR theo ngôn ngữ của record. Mỗi video có một entry; video không có chữ vẫn có thể có `ocr` rỗng.

OCR hiện được đóng gói bằng Docker:

```powershell
cd processing
docker compose -f docker-compose.ocr.yml build
docker compose -f docker-compose.ocr.yml run --rm ocr
cd ..
```

Compose mount video và dataset read-only, ghi kết quả ra host trong `processing/data/`, đồng thời dùng volume để cache model. Cấu hình PaddleOCR hiện dùng GPU và image PaddlePaddle 2.6.1/CUDA 11.7.

Ánh xạ ngôn ngữ: `english → en`, `chinese → ch`, `korean → korean`, `russian → ru`, `arabic → arabic`.

Đầu ra: `processing/data/metadata_new_ocr.json`. Các field chính gồm `video_id`, `video`, `path`, `start`, `end`, `ocr` và `ocr_phrases` (`text`, `score`). OCR xử lý video không có record/ngôn ngữ được hỗ trợ bằng cách bỏ qua và ghi log.

## 4. Speech-to-text

`processing/audio_processing.py` giải mã track audio về mono 16 kHz và chạy Faster-Whisper `small` theo ngôn ngữ khai báo trong dataset. Video không có audio hoặc không phát hiện speech vẫn được ghi với transcript rỗng.

Cài dependency:

```powershell
python -m pip install faster-whisper av
```

Chạy:

```powershell
python processing/audio_processing.py
```

Cấu hình chính: CUDA, `float16`, beam size 1, 8 worker giải mã, 4 worker Whisper, sample rate 16 kHz. Script hiện cấu hình CUDA cố định, nên cần GPU NVIDIA/CUDA; không tự chuyển sang CPU.

Đầu ra: `processing/data/metadata_audio.json`. Mỗi record gồm `video_id`, `video`, `path`, `start`, `end`, `audio` và `audio_phrases` (`text`, `score`, `start`, `end`). Ngôn ngữ được ánh xạ sang mã Whisper: `english → en`, `chinese → zh`, `korean → ko`, `russian → ru`, `arabic → ar`.

## 5. Đánh giá retrieval

Cả hai evaluator dùng `video_description` làm query mặc định, đánh giá query trên candidate pool video có trong index, rồi báo cáo R@1, R@5, R@10, MRR, median rank và mean rank tổng thể/theo ngôn ngữ. OCR/audio là BM25 riêng; bonus chỉ cộng khi score qua ngưỡng và có ít nhất một term hiếm trong caption.

### Qwen evaluator

```powershell
python evaluate/evaluate_multivent_1K_full.py
```

Mặc định dùng:

- `processing/data/index_multivent.faiss`
- `processing/data/metadata_multivent.json`
- `processing/data/metadata_new_ocr.json`
- `processing/data/metadata_audio.json`
- Model query: `Qwen/Qwen3-VL-Embedding-2B`

Kết quả mặc định: `evaluation_multivent_full_results.json` ở thư mục gốc.

### CLIP evaluator

```powershell
python evaluate/evaluate_multivent_1k_full_v2.py
```

Mặc định dùng:

- `processing/data/index_multivent_clip_vit_b32_multilingual.faiss`
- `processing/data/embeddings_multivent_clip_vit_b32_multilingual.npy`
- `processing/data/metadata_multivent_clip_vit_b32_multilingual.json`
- OCR/audio metadata như nhánh Qwen
- Model query: `sentence-transformers/clip-ViT-B-32-multilingual-v1`

Kết quả mặc định: `evaluate/evaluation_multivent_1k_full_v2_results.json`.

Cả hai evaluator hỗ trợ `--limit N`, `--batch-size N`, `--query-field FIELD`, `--bonus-weights OCR AUDIO`, `--ocr-min-score`, `--audio-min-score`, `--rare-ratio`, `--output PATH`, cùng đường dẫn tùy chỉnh `--json`, `--index`, `--metadata`, `--ocr`, `--audio`. Evaluator CLIP v2 có thêm `--embeddings PATH`.

Ví dụ chạy nhanh:

```powershell
python evaluate/evaluate_multivent_1K_full.py --limit 50 --batch-size 4
python evaluate/evaluate_multivent_1k_full_v2.py --limit 50 --batch-size 4
```

Tham số fusion mặc định ở cả hai evaluator: bonus weights OCR/audio `0.05/0.05`, BM25 min score `15/15`, rare ratio `0.01`, batch query `8`. Chỉnh ngưỡng/trọng số không cần tạo lại video embedding; thay model, frame sampling hoặc video corpus thì cần tạo lại index tương ứng.

Thời gian trong JSON và terminal tên là `encoding_and_scoring_seconds` và `average_seconds_per_query`. Phép đo hiện bắt đầu sau khi tải model và kết thúc sau khi encode query, tính raw embedding/BM25 scores; không bao gồm tải dữ liệu/model ban đầu hay toàn bộ phần xuất báo cáo.

## 6. Kết quả đã ghi nhận

Hai kết quả dưới đây được chạy trên cùng 1.406 query/candidate và dùng cùng OCR/audio metadata. Đây là hai không gian embedding riêng, không so sánh thời gian tổng end-to-end nếu thiết bị/cache khác nhau.

### Qwen3-VL-Embedding-2B (768 chiều)

| Phương pháp | R@1 | R@5 | R@10 | MRR | Median Rank | Mean Rank |
|---|---:|---:|---:|---:|---:|---:|
| VLM | 31.22% | 61.02% | 73.40% | 0.4448 | 4.0 | 38.52 |
| OCR | 30.94% | 49.86% | 54.13% | 0.3942 | 6.0 | 466.21 |
| Audio | 34.64% | 45.16% | 48.01% | 0.3936 | 25.0 | 558.09 |
| VLM+OCR | 41.25% | 69.20% | 78.45% | 0.5353 | 2.0 | 35.55 |
| VLM+Audio | 44.74% | 68.35% | 77.81% | 0.5540 | 2.0 | 34.99 |
| VLM+OCR+Audio | 48.58% | 71.98% | 79.66% | 0.5888 | 2.0 | 33.53 |

Thời gian encode query và chấm điểm: **245.590 giây tổng**, trung bình **0.1747 giây/query**. Không tính tải dữ liệu/model ban đầu.

### Multilingual CLIP ViT-B/32 (512 chiều)

| Phương pháp | R@1 | R@5 | R@10 | MRR | Median Rank | Mean Rank |
|---|---:|---:|---:|---:|---:|---:|
| CLIP | 8.46% | 23.68% | 30.80% | 0.1597 | 57.0 | 199.71 |
| OCR | 30.94% | 49.86% | 54.13% | 0.3942 | 6.0 | 466.21 |
| Audio | 34.64% | 45.16% | 48.01% | 0.3936 | 25.0 | 558.09 |
| CLIP+OCR | 26.67% | 45.95% | 53.41% | 0.3566 | 7.5 | 124.35 |
| CLIP+Audio | 35.42% | 49.93% | 56.76% | 0.4242 | 6.0 | 121.05 |
| CLIP+OCR+Audio | 41.11% | 58.11% | 64.51% | 0.4898 | 3.0 | 99.72 |

Thời gian encode query và chấm điểm: **16.134 giây tổng**, trung bình **0.0115 giây/query**. Không tính tải dữ liệu/model ban đầu.

## 7. Định dạng kết quả

FAISS index sử dụng `IndexFlatIP` với embedding L2-normalized, do đó inner product tương ứng cosine similarity. Metadata có một object cho mỗi row index; `video_id` là khóa ghép với query/dataset.

OCR/audio metadata lưu chuỗi đầy đủ ở `ocr`/`audio` và các phrase/segment riêng ở `ocr_phrases`/`audio_phrases`. File kết quả evaluation có `evaluation` (cấu hình và input), `metrics`, breakdown theo ngôn ngữ, `timing` và `results` chi tiết từng query/top-10.

## Ghi chú vận hành

- Không đổi tên/xóa video hoặc sắp xếp lại embedding, metadata riêng lẻ sau khi tạo index. Nếu thay video corpus, tạo lại cả bộ artifact của model tương ứng.
- Qwen và CLIP có dimension/model khác nhau; tuyệt đối không đưa text embedding của model này so với video embedding của model kia.
- File `metadata_new_ocr.json` và `metadata_audio.json` được dùng chung giữa hai evaluator vì chúng là tín hiệu BM25 độc lập với không gian embedding.
- Video lỗi có thể bị skip trong lúc tạo embedding; kiểm tra log `[SKIP]` và số vector/metadata đã lưu.
- `prepare/download_videos.py` có thể resume; kiểm tra `prepare/download_failures.json` sau lượt tải.
- Kết quả phụ thuộc phiên bản model, thiết bị, CUDA, batch size và artifacts đầu vào. Thời gian average/query là tổng thời gian encode/scoring chia số query, không phải latency được đo riêng cho mỗi query.
