# MSVD — xử lý và đánh giá truy xuất video

Thư mục này chứa dữ liệu MSVD và các pipeline tạo embedding/metadata, đánh giá
Qwen3-VL, cùng các baseline CLIP, CLIP4Clip, LanguageBind và X-CLIP.

Chạy các lệnh PowerShell bên dưới từ **thư mục gốc repository**
(`C:\Users\ADMIN\Desktop\do an`). Các script dùng đường dẫn dựa trên vị trí
file, không phụ thuộc vào thư mục hiện hành.

## Cấu trúc

```text
MSVD_data/
├── msvd_train.json, msvd_val.json, msvd_test.json
├── Video/
│   ├── train/
│   ├── val/
│   └── test/
├── down_msvd.py
├── processing/
│   ├── video_processing.py
│   ├── audio_processing.py
│   ├── ocr_processing.py
│   ├── Dockerfile.ocr
│   ├── docker-compose.ocr.yml
│   └── data/                 # index, metadata, cache, thumbnails
├── evaluate/
│   └── evaluation_msvd.py    # Qwen3-VL evaluation
└── msvd_evaluate/
    ├── clip/
    ├── clip4clip/
    ├── languagebind/
    ├── xclip/
    ├── features/
    ├── results/
    ├── checkpoints/
    └── cache/
```

Official splits: 1,200 train, 100 validation, and 670 test videos. Fine-tuning
uses train/val; test is reserved for final evaluation.

## Tải dữ liệu (nếu chưa có)

Từ repository root, cài downloader dependency và tải đủ splits:

```powershell
python -m pip install huggingface_hub
python .\MSVD_data\down_msvd.py --output .\MSVD_data --splits train val test
```

Tham số `--output` đặt JSON và video đúng vào thư mục `MSVD_data`. Tải video
cần internet và khoảng 1.8 GB dung lượng cho archive.

## Cài thư viện

Trước tiên cài PyTorch/torchvision tương thích với CUDA/GPU của máy (hoặc bản
CPU nếu không dùng GPU), theo hướng dẫn tại
[pytorch.org](https://pytorch.org/get-started/locally/). Sau đó, từ repository
root, cài dependencies cho downloader, audio, Qwen và các baseline:

```powershell
python -m pip install -r .\MSVD_data\requirements.txt
```

OCR dùng PaddleOCR/PaddlePaddle với phiên bản CUDA riêng. Để tránh xung đột
dependencies, OCR được tách khỏi requirements này và nên chạy bằng Docker như
hướng dẫn bên dưới; danh sách package OCR nằm trong
[requirements-ocr.txt](../requirements-ocr.txt).

Khi chạy đánh giá, `--ocr` và `--audio` có thể dùng để chỉ định metadata khác;
`--ocr-bonus-weight`, `--audio-bonus-weight`, `--ocr-min-score`,
`--audio-min-score` và `--rare-ratio` điều chỉnh fusion. Dùng `--no-ocr` hoặc
`--no-audio` để tắt riêng từng nguồn. Nếu metadata không có transcript/OCR
dùng được, evaluator sẽ cảnh báo và nguồn đó không làm thay đổi điểm fusion.

## Pipeline xử lý và đánh giá Qwen3-VL

### Tạo index video

```powershell
python .\MSVD_data\processing\video_processing.py
```

Script đọc `Video/test`, tạo embedding 768 chiều và ghi:

- `MSVD_data/processing/data/index_msvd.faiss`
- `MSVD_data/processing/data/metadata_msvd.json`

Chạy lại sẽ ghi đè hai file index/metadata này. Model tải về ở lần chạy đầu;
GPU khoảng 6 GB VRAM trở lên được khuyến nghị. Nếu decoder video lỗi, script
thử dùng frame đầu tiên làm fallback.

### Đánh giá Qwen3-VL kết hợp OCR/audio

Sau khi tạo index và metadata OCR/audio:

```powershell
python .\MSVD_data\evaluate\evaluation_msvd.py
```

Mặc định đánh giá tất cả captions trên tập test. VLM là điểm nền; OCR và
transcript được so khớp bằng BM25, chỉ cộng bonus khi trùng từ hiếm trong
caption. Kết quả báo riêng metrics VLM, từng nguồn văn bản và fusion. Nếu
metadata OCR/audio chưa được tạo, chạy hai bước xử lý ở phần dưới trước. Các
lựa chọn hữu ích:

```powershell
python .\MSVD_data\evaluate\evaluation_msvd.py --first-caption
python .\MSVD_data\evaluate\evaluation_msvd.py --limit 50 --batch-size 4
python .\MSVD_data\evaluate\evaluation_msvd.py --no-audio
python .\MSVD_data\evaluate\evaluation_msvd.py --no-ocr
```

Kết quả mặc định được lưu ở `MSVD_data/evaluation_msvd_results.json`; caption
embeddings cache ở `MSVD_data/processing/data/`.

## Audio và OCR

Hai bước này độc lập với việc tạo index:

```powershell
python .\MSVD_data\processing\audio_processing.py
python .\MSVD_data\processing\ocr_processing.py
```

Chúng đọc `Video/test` và ghi lần lượt:

- `MSVD_data/processing/data/metadata_msvd_audio.json`
- `MSVD_data/processing/data/metadata_msvd_ocr.json`

Audio và OCR hiện được cấu hình dùng GPU NVIDIA. Audio yêu cầu CUDA tương thích
với Faster-Whisper; OCR yêu cầu PaddlePaddle GPU. Không nên chạy đồng thời
nhiều model trên GPU có bộ nhớ hạn chế.

Lưu ý: các video trong `Video/test` hiện tại không có audio stream, nên file
`metadata_msvd_audio.json` có thể chứa transcript rỗng và audio sẽ không đóng
góp vào fusion. Evaluator sẽ cảnh báo nếu không tìm thấy transcript.

### Chạy OCR bằng Docker

Docker Desktop cần hỗ trợ NVIDIA GPU và NVIDIA Container Toolkit. Từ repository
root:

```powershell
docker compose -f .\MSVD_data\processing\docker-compose.ocr.yml build
docker compose -f .\MSVD_data\processing\docker-compose.ocr.yml run --rm ocr
```

Video được mount chỉ đọc; OCR JSON được ghi vào
`MSVD_data/processing/data/metadata_msvd_ocr.json`.

## Baseline CLIP, CLIP4Clip, LanguageBind và X-CLIP

Mỗi baseline cần chạy bước `*_processing.py` trước, rồi mới chạy
`*_evaluate.py`. Ví dụ CLIP:

```powershell
python .\MSVD_data\msvd_evaluate\clip\clip_processing.py
python .\MSVD_data\msvd_evaluate\clip\clip_evaluate.py
```

CLIP4Clip, LanguageBind và X-CLIP có các cặp processing/evaluate cùng tên
trong các thư mục tương ứng. Hướng dẫn đầy đủ và lệnh chạy từng baseline nằm ở
[msvd_evaluate/README.md](./msvd_evaluate/README.md).

Các script fine-tune có sẵn cho CLIP4Clip, LanguageBind và X-CLIP; ví dụ:

```powershell
python .\MSVD_data\msvd_evaluate\clip4clip\clip4clip_finetune.py
```

Fine-tune đánh giá validation sau mỗi epoch và lưu checkpoint có validation
t2v R@1 tốt nhất; hiện chưa có early stopping. Sau đó truyền checkpoint cho
cả processing và evaluation bằng `--checkpoint`. Checkpoints, features,
metrics và frame cache của các baseline được lưu trong các thư mục dùng chung
`MSVD_data/msvd_evaluate/checkpoints`, `MSVD_data/msvd_evaluate/features`,
`MSVD_data/msvd_evaluate/results` và `MSVD_data/msvd_evaluate/cache`.

## So sánh kết quả

Sau khi đã có kết quả baseline:

```powershell
python .\MSVD_data\msvd_evaluate\compare.py
```

Script so sánh những file kết quả hiện có với kết quả Qwen3-VL.
