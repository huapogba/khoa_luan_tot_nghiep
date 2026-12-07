# MultiVENT Base Data

Thư mục này chứa bộ dữ liệu, video và pipeline tiền xử lý dùng để xây dựng hệ thống tìm kiếm video trên tập dữ liệu **MultiVENT**. Quy trình gồm ba nguồn đặc trưng: embedding hình ảnh/video, OCR chữ trong khung hình và transcript giọng nói.

Các kết quả đã xử lý được đánh giá bằng truy vấn `video_description` trong `multivent_base.json`. Kết quả tổng hợp hiện có trong `evaluation_multivent_full_results.json`.

## Tổng quan dữ liệu

Thư mục hiện tại gồm:

- `multivent_base.json`: metadata chính của bộ dữ liệu, có trường `video_id`, URL, mô tả, ngôn ngữ và sự kiện.
- `multivent_base.csv`: bản CSV tương đương với JSON để tiện tải và phân tích.
- `video/`: các video đã tải xuống theo `video_id`.
- `processing/`: pipeline OCR, audio và video embedding.
- `evaluate/`: script đánh giá kết hợp VLM + OCR + audio.
- `evaluation_multivent_full_results.json`: kết quả đánh giá chi tiết do pipeline tạo ra.
- `báo cáo ngày 5 tháng 10.docx`: tài liệu báo cáo đi kèm.

Trong trạng thái hiện tại:

| Thông tin | Số lượng |
|---|---:|
| Dòng metadata trong `multivent_base.json` | 2.396 |
| Video đã tải và đã được file pipeline nhận diện | 1.406 |
| English | 496 |
| Korean | 496 |
| Chinese | 484 |
| Russian | 470 |
| Arabic | 450 |

Các ngôn ngữ bên trên tương ứng với tên ngôn ngữ trong JSON: `english`, `korean`, `chinese`, `russian`, `arabic`.

> Chênh lệch giữa số dòng JSON và số video hiện có là do tập dữ liệu gốc lớn hơn tập video đã tải/xử lý. Evaluation chỉ lấy các video thực sự có trong FAISS index làm candidate pool.

## Cấu trúc thư mục

```text
multivent_base_data/
├── multivent_base.json
├── multivent_base.csv
├── evaluation_multivent_full_results.json
├── prepare/
│   └── download_videos.py
├── video/
│   ├── <video_id>.mp4
│   └── ...
├── processing/
│   ├── video_processing.py
│   ├── audio_processing.py
│   ├── ocr_processing.py
│   ├── Dockerfile.ocr
│   ├── docker-compose.ocr.yml
│   ├── requirements-ocr.txt
│   └── data/
│       ├── index_multivent.faiss
│       ├── metadata_multivent.json
│       ├── metadata_new_ocr.json
│       └── metadata_audio.json
└── evaluate/
    └── evaluate_multivent_1K_full.py
```

## Yêu cầu môi trường

Khuyến nghị chạy trên Windows, PowerShell, Python 3.10 trở lên.

Các pipeline khác nhau cần phần mềm bổ sung:

- Tải video: [yt-dlp](https://github.com/yt-dlp/yt-dlp), `ffmpeg`.
- Audio: NVIDIA GPU, CUDA và các thư viện `faster-whisper`, `PyAV`.
- Video embedding: NVIDIA GPU được khuyến nghị, `PyTorch`, `sentence-transformers`, `qwen-vl-utils`, `faiss-cpu` hoặc `faiss-gpu`, OpenCV.
- OCR: Docker Desktop, Docker Compose và NVIDIA Container Toolkit/NVIDIA GPU support.
- Evaluation: `faiss-cpu`, `torch`, `numpy`, `sentence-transformers`.

Mọi script đều tính đường dẫn dựa trên vị trí của thư mục này, do đó nên chạy lệnh từ thư mục `multivent_base_data` thay vì `cd` sang thư mục con.

## Bước 1: Tải video

Script `prepare/download_videos.py` đọc URL từ `multivent_base.json` hoặc `multivent_base.csv`, tránh tải trùng video, tiếp tục tải file `.part` và ghi danh sách lỗi vào `prepare/download_failures.json`.

Cài đặt công cụ:

```powershell
python -m pip install yt-dlp
winget install Gyan.FFmpeg
```

Chạy thử, xem danh sách video còn thiếu mà không tải:

```powershell
python prepare/download_videos.py --dry-run
```

Tải tối đa 20 video để kiểm tra:

```powershell
python prepare/download_videos.py --limit 20 --delay 2
```

Tải toàn bộ:

```powershell
python prepare/download_videos.py
```

Nếu YouTube yêu cầu xác thực, có thể truyền cookie từ trình duyệt:

```powershell
python prepare/download_videos.py --cookies-from-browser chrome
python prepare/download_videos.py --cookies-from-browser firefox
```

Các tham số chính:

- `--dataset`: file CSV/JSON dataset, mặc định `multivent_base.json`.
- `--output-dir`: thư mục lưu video, mặc định `video`.
- `--limit`: giới hạn số video trong lần chạy; `0` là tải tất cả.
- `--delay`: giây chờ giữa hai lần tải.
- `--retries`: số lần thử lại khi yt-dlp gặp lỗi.
- `--concurrent-fragments`: số fragment tải song song.
- `--format`: định dạng/video quality do yt-dlp sử dụng.

File dạng định dạng riêng như `abc.f136.mp4` hoặc `.part` không được coi là video hoàn chỉnh trong pipeline xử lý.

## Bước 2: Video embedding

`processing/video_processing.py` đọc toàn bộ video trong `video/`, mã hóa bằng **Qwen/Qwen3-VL-Embedding-2B**, chuẩn hóa vector và tạo FAISS inner-product index.

Cài đặt:

```powershell
python -m pip install torch torchvision torchaudio
python -m pip install sentence-transformers "transformers>=4.57.0" qwen-vl-utils accelerate opencv-python faiss-cpu tqdm
```

Chạy:

```powershell
python processing/video_processing.py
```

Cấu hình mặc định:

- Model: `Qwen/Qwen3-VL-Embedding-2B`
- Chiều embedding: 768
- Batch size: 1
- Sampling: 1 fps, tối đa 48 frame/video
- Thiết bị: CUDA nếu có, ngược lại CPU
- Dữ liệu đầu ra nằm trong `processing/data/`

Đầu ra:

- `processing/data/index_multivent.faiss`: FAISS `IndexFlatIP` với vector đã L2-normalize.
- `processing/data/metadata_multivent.json`: metadata của từng row, thứ tự trùng với index.
- `processing/data/thumbnails_multivent/`: thumbnail fallback nếu pipeline cần tạo frame đầu.

File lỗi hoặc video không encode được sẽ được bỏ qua và metadata sẽ chỉ chứa các video encode thành công.

## Bước 3: OCR

`processing/ocr_processing.py` lấy tối đa 4 frame phân bố đều trong từng video, sau đó chạy PaddleOCR theo ngôn ngữ trong dataset.

Ảnh Docker được định nghĩa trong:

- `processing/Dockerfile.ocr`
- `processing/docker-compose.ocr.yml`
- `processing/requirements-ocr.txt`

Build Docker image:

```powershell
cd processing
docker compose -f docker-compose.ocr.yml build
```

Chạy OCR:

```powershell
docker compose -f docker-compose.ocr.yml run --rm ocr
```

Hoặc quay lại thư mục gốc:

```powershell
docker compose -f processing/docker-compose.ocr.yml run --rm ocr
```

Lệnh Compose thứ hai dùng đường dẫn compose tương đối; lệnh này phụ thuộc Docker Compose parse đường dẫn volume theo vị trí file Compose. Cách ổn định nhất là `cd processing` trước khi chạy.

Compose mount:

- `../video/` vào container ở chế độ read-only.
- `../multivent_base.json` vào container ở chế độ read-only.
- `./data/` để lưu kết quả ra máy host.
- Named volume `ocr_model_cache` để cache model PaddleOCR.

Cấu hình OCR:

| Ngôn ngữ trong JSON | Mã PaddleOCR |
|---|---|
| `english` | `en` |
| `chinese` | `ch` |
| `korean` | `korean` |
| `russian` | `ru` |
| `arabic` | `arabic` |

Đầu ra: `processing/data/metadata_new_ocr.json`.

Mỗi record gồm:

- `video_id`, `video`, `path`, `clip_path`
- `start` và `end`
- `ocr`: toàn bộ text OCR ghép bằng newline
- `ocr_phrases`: từng cụm text kèm confidence `score`

PaddleOCR yêu cầu NVIDIA GPU trong cấu hình hiện tại (`use_gpu=True`) và image PaddlePaddle 2.6.1 với CUDA 11.7.

## Bước 4: Speech-to-text

`processing/audio_processing.py`:

1. Giải mã audio trực tiếp sang mono 16 kHz.
2. Chạy Faster-Whisper theo ngôn ngữ của từng video.
3. Giữ câu, timestamp và confidence.
4. Tạo entry rỗng cho video không có track audio hoặc không phát hiện được speech.

Cài đặt:

```powershell
python -m pip install faster-whisper av
```

Chạy:

```powershell
python processing/audio_processing.py
```

Cấu hình mặc định:

- Model: Whisper `small`
- Device: CUDA
- Compute type: `float16`
- Beam size: 1
- Audio decode workers: 8
- Whisper workers: 4
- Sample rate: 16 kHz

Đầu ra: `processing/data/metadata_audio.json`.

Mỗi record gồm:

- `video_id`, `video`, `path`, `clip_path`
- `start`, `end`
- `audio`: toàn bộ transcript ghép bằng newline
- `audio_phrases`: mỗi câu có `text`, `score`, `start`, `end`

Script có yêu cầu CUDA trong cấu hình mặc định. CPU không được bật tự động cho audio pipeline.

## Bước 5: Evaluation

`evaluate/evaluate_multivent_1K_full.py` không xử lý lại video. Script đọc các file offline sau:

```text
processing/data/index_multivent.faiss
processing/data/metadata_multivent.json
processing/data/metadata_new_ocr.json
processing/data/metadata_audio.json
multivent_base.json
```

Cài đặt:

```powershell
python -m pip install torch sentence-transformers faiss-cpu numpy
```

Chạy evaluation mặc định:

```powershell
python evaluate/evaluate_multivent_1K_full.py
```

Kết quả mặc định được ghi vào `evaluation_multivent_full_results.json`.

Chạy nhanh với 50 query:

```powershell
python evaluate/evaluate_multivent_1K_full.py --limit 50 --batch-size 4
```

Thay đổi ngưỡng bonus:

```powershell
python evaluate/evaluate_multivent_1K_full.py --ocr-min-score 12 --audio-min-score 12
python evaluate/evaluate_multivent_1K_full.py --bonus-weights 0.3 0.3
```

Các tùy chọn quan trọng:

| Tùy chọn | Ý nghĩa | Mặc định |
|---|---|---:|
| `--json` | File dataset/query | `multivent_base.json` |
| `--index` | FAISS index | `processing/data/index_multivent.faiss` |
| `--metadata` | Metadata tương ứng FAISS | `processing/data/metadata_multivent.json` |
| `--ocr` | Metadata OCR | `processing/data/metadata_new_ocr.json` |
| `--audio` | Metadata transcript | `processing/data/metadata_audio.json` |
| `--bonus-weights OCR AUDIO` | Trọng số bonus OCR và audio | `0.05 0.05` |
| `--ocr-min-score` | Ngưỡng BM25 OCR | `15` |
| `--audio-min-score` | Ngưỡng BM25 audio | `15` |
| `--rare-ratio` | Tỉ lệ xuất hiện tối đa để một từ được coi là rare trong caption | `0.01` |
| `--batch-size` | Batch khi encode truy vấn | `8` |
| `--limit N` | Chỉ đánh giá N query đầu tiên | Tất cả |
| `--output` | File JSON kết quả tùy chỉnh | `evaluation_multivent_full_results.json` |

### Cách fusion hoạt động

- VLM tạo cosine score giữa truy vấn và từng vector video.
- OCR và audio chạy BM25 riêng lẻ, có loại stopword và URL.
- CJK được chia thành character bigram; Korean dùng character bigram; Arabic được chuẩn hóa trước khi matching.
- OCR/audio chỉ cộng bonus khi BM25 vượt ngưỡng và query có ít nhất một từ rare giữa các caption.
- Điểm cuối:

```text
final = z_score(VLM) + 0.05 * bonus_ocr + 0.05 * bonus_audio
```

Nếu không có bonus, thứ hạng chỉ theo VLM.

## Định dạng output

### Metadata video embedding

```json
{
  "video_id": "t8lY-rjy7-Y",
  "video": "t8lY-rjy7-Y.mp4",
  "path": "C:\\...\\video\\t8lY-rjy7-Y.mp4",
  "duration": 112.5
}
```

### Metadata OCR

```json
{
  "video_id": "t8lY-rjy7-Y",
  "video": "t8lY-rjy7-Y.mp4",
  "start": 0.0,
  "end": 112.5,
  "ocr": "dòng OCR thứ nhất\ndòng OCR thứ hai",
  "ocr_phrases": [
    {
      "text": "dòng OCR thứ nhất",
      "score": 0.9821
    }
  ]
}
```

### Metadata audio

```json
{
  "video_id": "t8lY-rjy7-Y",
  "video": "t8lY-rjy7-Y.mp4",
  "start": 0.0,
  "end": 112.5,
  "audio": "nội dung transcript",
  "audio_phrases": [
    {
      "text": "nội dung transcript",
      "score": 0.9312,
      "start": 1.25,
      "end": 4.8
    }
  ]
}
```

## Quy trình chạy khuyến nghị

Từ thư mục gốc:

```powershell
# 1. Tải video còn thiếu
python prepare/download_videos.py

# 2. Tạo embedding video
python processing/video_processing.py

# 3. Chạy OCR bằng Docker
cd processing
docker compose -f docker-compose.ocr.yml run --rm ocr
cd ..

# 4. Chạy transcription
python processing/audio_processing.py

# 5. Đánh giá và tạo kết quả
python evaluate/evaluate_multivent_1K_full.py
```

Sau bước trên, kiểm tra `evaluation_multivent_full_results.json` để xem R@1, R@5, R@10, MRR, Median Rank, Mean Rank và kết quả theo từng ngôn ngữ.

## Kết quả đánh giá hiện có

File `evaluation_multivent_full_results.json` hiện đánh giá 1.406 query/candidate trên embedding 768 chiều. Một số metric tổng thể đã ghi nhận:

| Phương pháp | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| VLM | 31.22% | 61.02% | 73.40% | 0.4448 |
| OCR | 30.94% | 49.86% | 54.13% | 0.3942 |
| Audio | 34.64% | 45.16% | 48.01% | 0.3936 |
| Fusion | 48.58% | 71.98% | 79.66% | 0.5888 |

Fusion cải thiện R@1 và MRR so với từng nguồn độc lập trong kết quả hiện tại. Các số liệu chi tiết theo từng ngôn ngữ có trong `evaluation_multivent_full_results.json`.

## Ghi chú

- Không xóa hoặc đổi tên file video sau khi tạo index. Metadata phải khớp thứ tự row của FAISS.
- Khi thay model embedding hoặc tham số instruction/sampling, phải chạy lại `video_processing.py`.
- Khi thay OCR/audio metadata hoặc ngưỡng fusion, chỉ cần chạy lại evaluator; không cần encode lại video.
- Với file corrupted hoặc không thể đọc, audio/OCR/video pipeline có cơ chế bỏ qua ở từng mức tương ứng.
- Kết quả phụ thuộc cache model, GPU, phiên bản thư viện và chất lượng file video đã tải.
