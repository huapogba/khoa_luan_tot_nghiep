# TextVR Dataset Pipeline

Thư mục này chứa annotation TextVR, video train/test, dữ liệu OCR sidecar và các pipeline tìm kiếm video bằng caption. Pipeline có hai nhánh embedding độc lập:

- **Qwen3-VL-Embedding-2B**: mã hóa trực tiếp video, vector 1.024 chiều, evaluator gắn nhãn `vlm`.
- **CLIP ViT-B/32**: lấy mẫu frame video rồi mean-pool embedding ảnh, vector 512 chiều; query được mã hóa bằng cùng model CLIP. Evaluator gắn nhãn `clip`.

Cả hai nhánh có thể kết hợp điểm embedding với BM25 trên OCR và transcript. Index/metadata của hai nhánh không dùng thay thế cho nhau.

## Dữ liệu hiện có

| Hạng mục | Số lượng |
|---|---:|
| Annotation train | 10.596 |
| Annotation test | 2.727 |
| Video trong `Video/train/` | 7.869 |
| Video trong `Video/test/` | 2.727 |
| OCR metadata được evaluator dùng có text | 2.726 / 2.727 |
| Audio metadata có transcript | 0 / 2.727 |

Annotation test có các trường chính `path`, `captions_info`, `videos_info.split`, `videos_info.Kwai_OCR`. Evaluator dùng caption đầu tiên (`captions_info[0].caption`) làm query, ghép query với video qua tên file trong `path`, rồi xếp hạng trên toàn bộ candidate test.

Các category test hiện có: Activity (1.244), Cooking (115), Driving (134), Games (77), News_Movie (113), Sports (119), Street_View_Indoor (510), Street_View_Outdoor (415).

## Cấu trúc thư mục

```text
TextVR_data/
├── TextVR_train.json
├── TextVR_test.json
├── Video/
│   ├── train/
│   └── test/
├── Kwai_VideoOCR/                 # OCR sidecar gốc theo category
├── prepare/
│   └── download_textvr.py
├── processing/
│   ├── video_processing.py        # Qwen3-VL index
│   ├── video_processing_v2.py     # CLIP ViT-B/32 index
│   ├── ocr_processing.py          # PaddleOCR cục bộ
│   ├── audio_processing.py        # Faster-Whisper
│   ├── Dockerfile.ocr
│   ├── docker-compose.ocr.yml
│   ├── requirements-ocr.txt
│   ├── requirements-video-v2.txt
│   └── data/                      # FAISS, metadata OCR/audio
├── evaluate/
│   ├── evaluation_textVR_full.py
│   └── evaluation_textVR_full_v2.py
├── evaluation_textVR_full_results.json
├── evaluation_textVR_full_results_clip_vit_b32.json
└── README.md
```

`Kwai_VideoOCR/` là dữ liệu OCR sidecar đi kèm TextVR. Các file video `.mp4` không chứa OCR text; metadata OCR được nạp riêng khi evaluation.

## Cài và tải dataset

Python 3.10 trở lên được khuyến nghị. Từ thư mục gốc repository:

```powershell
python -m pip install gdown
python TextVR_data\prepare\download_textvr.py
```

Script tải archive TextVR chính thức, giải nén vào `TextVR_data/`, và tải annotation test từ nguồn chính thức nếu cần. Archive khoảng 5,4 GB. Tải có resume; file đích đã tồn tại được giữ nguyên trừ khi dùng `--overwrite`.

Chỉ định thư mục giải nén khác:

```powershell
python TextVR_data\prepare\download_textvr.py --output-dir "C:\data\TextVR_data"
```

Ghi đè file đã có:

```powershell
python TextVR_data\prepare\download_textvr.py --overwrite
```

## Video embedding

### Qwen3-VL-Embedding-2B

`processing/video_processing.py` mặc định lấy clip từ `Video/test/`, mã hóa video trực tiếp bằng Qwen3-VL và tạo FAISS `IndexFlatIP` trên vector đã L2-normalize.

| Cấu hình | Giá trị |
|---|---|
| Model | `Qwen/Qwen3-VL-Embedding-2B` |
| Dimension | 1.024 |
| Batch | 1 video |
| Lấy mẫu | 1 fps, tối đa 48 frame/video |
| Visual token budget | 1.024/video |
| Thiết bị | CUDA nếu có, nếu không dùng CPU |

Cài dependency và chạy từ `TextVR_data/`:

```powershell
python -m pip install torch torchvision torchaudio
python -m pip install sentence-transformers "transformers>=4.57.0" qwen-vl-utils accelerate opencv-python faiss-cpu tqdm
python processing\video_processing.py
```

Đầu ra:

- `processing/data/index_textVR.faiss`
- `processing/data/metadata_textVR.json`

Metadata row phải cùng thứ tự với FAISS index. Video không đọc/encode được sẽ bị bỏ qua và ghi log. Muốn xử lý train thay vì test, sửa `CLIPS_DIR` trong script từ `Video/test` thành `Video/train`.

### CLIP ViT-B/32

`processing/video_processing_v2.py` dùng `sentence-transformers/clip-ViT-B-32`, lấy frame đều (1 fps, tối đa 48 frame), encode ảnh theo batch 4, mean-pool rồi L2-normalize thành vector video. Đây là CLIP ViT-B/32 chuẩn, không phải text encoder multilingual.

Cài theo file requirements và chạy:

```powershell
python -m pip install -r TextVR_data\processing\requirements-video-v2.txt
python TextVR_data\processing\video_processing_v2.py
```

Đầu ra riêng, không ghi đè index Qwen:

- `processing/data/index_textVR_clip_vit_b32.faiss`
- `processing/data/metadata_textVR_clip_vit_b32.json`

Index CLIP có dimension 512. Muốn xử lý train, đổi `CLIPS_DIR` trong script tương tự nhánh Qwen.

## OCR

`processing/ocr_processing.py` chạy PaddleOCR tiếng Anh trên tối đa 4 frame mỗi clip trong `Video/test/`. Script resume dựa trên các clip đã ghi trong metadata và checkpoint mỗi 100 clip.

Mặc định output local là `processing/data/metadata_textvr_ocr.json`. Record có `video_id`, `video`, `ocr` và `ocr_phrases` (mỗi phrase có `text`, `score`).

Chạy OCR bằng Docker GPU:

```powershell
cd TextVR_data\processing
docker compose -f docker-compose.ocr.yml build
docker compose -f docker-compose.ocr.yml run --rm ocr
cd ..\..
```

Compose mount `Video/test` và `Video/train` read-only, ghi metadata vào `processing/data/`, và yêu cầu NVIDIA GPU support trong Docker. Cấu hình hiện dùng PaddleOCR 2.7.3, PaddlePaddle GPU base image CUDA 11.7.

Nếu cần dùng OCR local sinh ra thay cho metadata sidecar trong lệnh evaluation, truyền `--ocr processing/data/metadata_textvr_ocr.json`.

## Audio / speech-to-text

`processing/audio_processing.py` giải mã audio trực tiếp, resample mono 16 kHz và chạy Faster-Whisper `small` bằng tiếng Anh. Script resume các video đã có trong metadata; video không có speech vẫn có record với transcript rỗng.

Cài và chạy:

```powershell
python -m pip install faster-whisper av
python processing\audio_processing.py
```

Cấu hình hiện tại: CUDA, `float16`, beam size 1, 8 worker giải mã và 4 worker Whisper. Script không tự chuyển sang CPU. Output `processing/data/metadata_textvr_audio.json` có `audio` và `audio_phrases` (`text`, `score`, `start`, `end`).

## Retrieval evaluation

Cả hai evaluator dùng caption đầu tiên của mỗi test clip làm query và xếp hạng trên candidate pool tương ứng. Báo cáo gồm R@1, R@5, R@10, MRR, median rank, mean rank và breakdown theo category. BM25 OCR/ASR được tính riêng; bonus chỉ tác động đến score chính khi có lexical match đủ mạnh và từ được chia sẻ hiếm trong caption pool.

### Qwen evaluator

Chạy từ `TextVR_data/`:

```powershell
python evaluate\evaluation_textVR_full.py
```

Đọc mặc định:

- `TextVR_test.json`
- `processing/data/index_textVR.faiss`
- `processing/data/metadata_textVR.json`
- OCR: `processing/data/metadata_textvr_ocr_2.json`
- ASR: `processing/data/metadata_textvr_audio.json`

Ghi `evaluation_textVR_full_results.json` ở thư mục gốc. OCR mặc định là file `metadata_textvr_ocr_2.json` (OCR sidecar đã chuẩn bị cho evaluation); có thể override bằng `--ocr`. Ví dụ:

```powershell
python evaluate\evaluation_textVR_full.py --limit 50 --batch-size 4
python evaluate\evaluation_textVR_full.py `
  --ocr "C:\Users\ADMIN\Desktop\tan\TextVR_data\processing\data\metadata_textvr_ocr.json" `
  --audio "C:\Users\ADMIN\Desktop\tan\TextVR_data\processing\data\metadata_textvr_audio.json"
```

### CLIP evaluator

```powershell
python evaluate\evaluation_textVR_full_v2.py
```

Đọc mặc định index/metadata CLIP cùng `TextVR_test.json`, OCR `metadata_textvr_ocr_2.json` và audio `metadata_textvr_audio.json`. Ghi `evaluation_textVR_full_results_clip_vit_b32.json` ở thư mục gốc.

Chạy nhanh hoặc chỉnh tham số:

```powershell
python evaluate\evaluation_textVR_full_v2.py --limit 50 --batch-size 4
python evaluate\evaluation_textVR_full_v2.py --ocr-bonus-weight 0.2 --asr-bonus-weight 0.2 --ocr-min-score 1 --asr-min-score 1
```

Các evaluator hỗ trợ `--json`, `--index`, `--metadata`, `--ocr`, `--audio`, `--limit`, `--batch-size`, `--bonus-weight`/`--ocr-bonus-weight`, `--asr-bonus-weight`, `--ocr-min-score`, `--asr-min-score`, `--rare-ratio`, `--output`. Thời gian `encoding_and_scoring_seconds` và `average_seconds_per_query` đo encode query và raw scoring; không tính thời gian tải model/dữ liệu ban đầu hay toàn bộ quá trình xuất báo cáo.

## Kết quả đã ghi nhận

Các lần chạy dưới đây dùng 2.727 query/candidate, OCR có text ở 2.726 clip, ASR có transcript ở 0 clip. Thời gian là encode query và scoring, không tính tải model/dữ liệu ban đầu.

### Qwen3-VL-Embedding-2B (1.024 chiều)

| Phương pháp | R@1 | R@5 | R@10 | MRR | Median Rank | Mean Rank |
|---|---:|---:|---:|---:|---:|---:|
| VLM | 25.30% | 42.24% | 49.06% | 0.3383 | 11.0 | 150.77 |
| OCR | 20.50% | 33.48% | 38.47% | 0.2658 | 60.0 | 1295.28 |
| Audio | 0.00% | 0.00% | 0.00% | 0.0004 | 2727.0 | 2727.00 |
| VLM+OCR | 35.68% | 55.45% | 62.71% | 0.4509 | 4.0 | 115.65 |
| VLM+ASR | 25.30% | 42.24% | 49.06% | 0.3383 | 11.0 | 150.77 |
| VLM+OCR+ASR | 35.68% | 55.45% | 62.71% | 0.4509 | 4.0 | 115.65 |

Thời gian: **35.517 giây tổng**, trung bình **0.0130 giây/query**.

### CLIP ViT-B/32 (512 chiều)

| Phương pháp | R@1 | R@5 | R@10 | MRR | Median Rank | Mean Rank |
|---|---:|---:|---:|---:|---:|---:|
| CLIP | 12.83% | 27.50% | 34.07% | 0.2029 | 38.0 | 222.68 |
| OCR | 20.50% | 33.48% | 38.47% | 0.2658 | 60.0 | 1295.28 |
| Audio | 0.00% | 0.00% | 0.00% | 0.0004 | 2727.0 | 2727.00 |
| CLIP+OCR | 26.81% | 45.54% | 52.84% | 0.3573 | 8.0 | 157.49 |
| CLIP+ASR | 12.83% | 27.50% | 34.07% | 0.2029 | 38.0 | 222.68 |
| CLIP+OCR+ASR | 26.81% | 45.54% | 52.84% | 0.3573 | 8.0 | 157.49 |

Thời gian: **12.314 giây tổng**, trung bình **0.0045 giây/query**. Vì ASR không có transcript, các nhánh có ASR trùng với nhánh tương ứng không có ASR.

## Lưu ý

- Không dùng query embedding của model này với video embedding của model kia; Qwen và CLIP có dimension cũng như không gian vector khác nhau.
- Khi thay tập video, model hoặc frame sampling, tạo lại index và metadata tương ứng.
- OCR/ASR metadata có thể dùng chung giữa hai evaluator vì chúng được chấm bằng BM25, độc lập với embedding.
- Xem log `[SKIP]` khi clip lỗi/không đọc được; số row index phải bằng số record metadata.
- Kết quả và thời gian phụ thuộc model revision, thiết bị, CUDA, batch size và input artifacts.
