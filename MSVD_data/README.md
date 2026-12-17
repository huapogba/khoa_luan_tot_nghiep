# MSVD: video retrieval pipeline

Thư mục `MSVD_data` chứa dữ liệu MSVD và pipeline xây dựng, đánh giá truy xuất video từ văn bản. Có hai nhóm thí nghiệm:

- **Qwen3-VL + OCR/audio**: tạo FAISS index video 768 chiều, rồi đánh giá caption truy vấn trên toàn bộ video test; OCR/audio có thể cộng bonus vào điểm VLM.
- **CLIP, CLIP4Clip, LanguageBind, X-CLIP**: các baseline độc lập; video features được tạo trước rồi evaluator chấm toàn bộ caption. CLIP4Clip, LanguageBind và X-CLIP còn hỗ trợ fine-tuning trên train, chọn checkpoint theo validation.

Các script mặc định suy ra đường dẫn từ vị trí file. Lệnh bên dưới chạy từ repository root (`C:\Users\ADMIN\Desktop\tan`).

## Dữ liệu và trạng thái hiện có

| Split | Video | Caption |
|---|---:|---:|
| Train | 1.200 | 48.774 |
| Validation | 100 | 4.290 |
| Test | 670 | 27.763 |

Các file annotation có dạng `msvd_<split>.json`; mỗi record có `video_id`, tên video và danh sách `caption`. Video nằm trong `Video/train`, `Video/val`, `Video/test`.

Artifacts hiện có trong `processing/data/` gồm Qwen FAISS index/metadata, OCR/audio metadata và caption embedding cache. OCR hiện có text ở 218/670 video test. Audio metadata có 670 record nhưng hiện không có transcript; vì vậy audio không làm thay đổi fusion cho lần chạy hiện tại.

## Cấu trúc thư mục

```text
MSVD_data/
├── down_msvd.py
├── msvd_train.json
├── msvd_val.json
├── msvd_test.json
├── Video/
│   ├── train/
│   ├── val/
│   └── test/
├── processing/
│   ├── video_processing.py       # Qwen3-VL index
│   ├── audio_processing.py       # Faster-Whisper transcript
│   ├── ocr_processing.py         # PaddleOCR
│   ├── docker-compose.ocr.yml
│   ├── Dockerfile.ocr
│   └── data/                     # FAISS, metadata, caption cache
├── evaluate/
│   └── evaluation_msvd.py        # Qwen3-VL + OCR/audio evaluation
├── msvd_evaluate/
│   ├── clip/
│   ├── clip4clip/
│   ├── languagebind/
│   ├── xclip/
│   ├── features/
│   ├── results/
│   ├── checkpoints/
│   ├── cache/
│   ├── msvd_common.py
│   ├── finetune_common.py
│   ├── clip_encoder.py
│   ├── compare.py
│   └── README.md
├── evaluation_msvd_results.json
├── requirements.txt
└── README.md
```

## Cài đặt

Cài PyTorch phù hợp với CUDA/GPU của máy trước nếu cần GPU. Sau đó cài các dependency chung từ repository root:

```powershell
python -m pip install -r .\MSVD_data\requirements.txt
```

`requirements.txt` gồm PyTorch, Transformers, Sentence-Transformers, Qwen video utilities, OpenCV, FAISS, Faster-Whisper, PyAV và Hugging Face Hub. OCR được tách riêng khỏi môi trường pip chung vì PaddlePaddle/CUDA có yêu cầu phiên bản riêng; chạy bằng Docker theo phần OCR bên dưới.

## 1. Tải dataset

MSVD downloader lấy annotation và archive video từ Hugging Face. Mặc định chỉ tải split test:

```powershell
python -m pip install huggingface_hub
python .\MSVD_data\down_msvd.py
```

Tải đủ splits để fine-tune:

```powershell
python .\MSVD_data\down_msvd.py --output .\MSVD_data --splits train val test
```

Archive video khoảng 1,8 GB. File được cache bởi Hugging Face và video đã giải nén sẽ được bỏ qua ở lần chạy sau. Dùng `--delete-zip` để xóa archive trong Hugging Face cache sau khi giải nén nếu cần giải phóng dung lượng. Các tùy chọn chính: `--output`, `--splits train val test`, `--delete-zip`.

## 2. Tạo Qwen video index

`processing/video_processing.py` mã hóa video trực tiếp bằng `Qwen/Qwen3-VL-Embedding-2B`. Cấu hình hiện tại truncate embedding xuống 768 chiều, dùng batch một video, lấy mẫu 1 fps với tối đa 48 frame/video và visual token budget 1.024. Vector được L2-normalize rồi thêm vào FAISS `IndexFlatIP`.

```powershell
python .\MSVD_data\processing\video_processing.py
```

Input mặc định là `Video/test`. Đầu ra:

- `processing/data/index_msvd.faiss`
- `processing/data/metadata_msvd.json`

Metadata row phải trùng thứ tự với FAISS index. Video không encode được sẽ thử fallback sang frame đầu tiên; nếu cả video lẫn frame đều lỗi thì video bị bỏ qua. Chạy lại tạo lại và ghi đè index/metadata. Model này cần GPU được khuyến nghị; cân nhắc VRAM khi đổi batch hoặc token budget.

## 3. OCR

`processing/ocr_processing.py` chạy PaddleOCR tiếng Anh trên tối đa 4 frame lấy đều trong mỗi video test. Output `processing/data/metadata_msvd_ocr.json` có `video_id`, `ocr`, `ocr_phrases` (phrase và confidence score), cùng thông tin video/thời lượng. Cấu hình OCR dùng GPU.

Docker Compose được đặt trong `MSVD_data/processing/`, còn `requirements-ocr.txt` ở repository root. Chạy từ root:

```powershell
docker compose -f .\MSVD_data\processing\docker-compose.ocr.yml build
docker compose -f .\MSVD_data\processing\docker-compose.ocr.yml run --rm ocr
```

Cần Docker Desktop có NVIDIA GPU support/NVIDIA Container Toolkit. Image hiện dùng PaddlePaddle GPU base CUDA 11.7 và cài dependency từ `requirements-ocr.txt` ở root. Video được mount read-only; kết quả lưu về host trong `MSVD_data/processing/data/`.

## 4. Audio transcription

`processing/audio_processing.py` giải mã audio trực tiếp về mono 16 kHz và chạy Faster-Whisper `small` bằng tiếng Anh. Cấu hình hiện tại: CUDA, `float16`, beam size 1, 8 worker decode, 4 worker Whisper. Script yêu cầu CUDA trong cấu hình hiện tại và không tự chuyển sang CPU.

```powershell
python .\MSVD_data\processing\audio_processing.py
```

Output `processing/data/metadata_msvd_audio.json` chứa `audio` transcript đầy đủ và `audio_phrases` với text, confidence score, start/end timestamp. Video không có audio hoặc không nhận diện được speech vẫn có entry transcript rỗng. Trong dữ liệu hiện tại cả 670 video test đều không có transcript.

## 5. Đánh giá Qwen + OCR/audio

Sau khi tạo index và metadata cần dùng:

```powershell
python .\MSVD_data\evaluate\evaluation_msvd.py
```

Evaluator mặc định đọc test captions, Qwen index/metadata, OCR metadata và audio metadata. T2v dùng từng caption làm query trên candidate videos; v2t dùng mỗi video làm query trên tất cả caption, xếp hạng theo caption khớp tốt nhất. Dùng `--first-caption` để chạy một query/video thay vì toàn bộ caption.

Ví dụ:

```powershell
python .\MSVD_data\evaluate\evaluation_msvd.py --limit 50 --batch-size 4
python .\MSVD_data\evaluate\evaluation_msvd.py --no-audio
python .\MSVD_data\evaluate\evaluation_msvd.py --no-ocr
python .\MSVD_data\evaluate\evaluation_msvd.py --first-caption
```

Các tùy chọn quan trọng:

| Tùy chọn | Ý nghĩa |
|---|---|
| `--json`, `--index`, `--metadata` | Dataset, FAISS index và metadata đầu vào |
| `--ocr`, `--audio` | Metadata văn bản cho OCR/transcript |
| `--no-ocr`, `--no-audio` | Tắt riêng nguồn tương ứng |
| `--ocr-bonus-weight`, `--audio-bonus-weight` | Trọng số bonus |
| `--ocr-min-score`, `--audio-min-score` | Ngưỡng BM25 để bonus có thể được cộng |
| `--rare-ratio` | Tỷ lệ caption document frequency tối đa để coi term là hiếm |
| `--first-caption` | Chỉ dùng caption đầu tiên của mỗi video |
| `--batch-size`, `--limit` | Batch encode và giới hạn video để chạy thử |
| `--cache`, `--no-cache` | File cache caption embedding hoặc tắt cache |
| `--output` | Đường dẫn JSON kết quả |

OCR/audio dùng BM25. Fusion chuẩn hóa VLM theo từng query rồi cộng bonus chỉ khi điểm BM25 vượt ngưỡng và có match term hiếm. Nếu metadata không có transcript/OCR usable, nguồn tương ứng không tạo bonus. Kết quả mặc định: `MSVD_data/evaluation_msvd_results.json`.

### Kết quả Qwen ghi nhận (t2v)

Kết quả dưới đây dùng 27.763 caption làm query trên 670 video test:

| Phương pháp | R@1 | R@5 | R@10 | MRR | MdR | MeanR |
|---|---:|---:|---:|---:|---:|---:|
| VLM | 57.64% | 82.92% | 88.92% | 0.6884 | 1.0 | 8.87 |
| Fusion | 57.50% | 82.93% | 88.93% | 0.6875 | 1.0 | 8.86 |
| OCR | 0.44% | 0.52% | 0.53% | 0.0072 | 670.0 | 533.46 |

Thời gian được ghi nhận là 2.227 giây tổng (0.0001 giây/query). Caption embedding cache có thể làm lần chạy sau nhanh hơn; nếu cache miss, thời gian bao gồm cả việc nạp model trong `encode_captions`.

## 6. Baseline CLIP, CLIP4Clip, LanguageBind, X-CLIP

Mỗi baseline có bước tạo video feature và evaluator riêng. Chạy đủ các baseline và fine-tuning options trong [msvd_evaluate/README.md](./msvd_evaluate/README.md).

Baseline zero-shot:

```powershell
python .\MSVD_data\msvd_evaluate\clip\clip_processing.py
python .\MSVD_data\msvd_evaluate\clip\clip_evaluate.py

python .\MSVD_data\msvd_evaluate\clip4clip\clip4clip_processing.py
python .\MSVD_data\msvd_evaluate\clip4clip\clip4clip_evaluate.py

python .\MSVD_data\msvd_evaluate\languagebind\languagebind_processing.py
python .\MSVD_data\msvd_evaluate\languagebind\languagebind_evaluate.py

python .\MSVD_data\msvd_evaluate\xclip\xclip_processing.py
python .\MSVD_data\msvd_evaluate\xclip\xclip_evaluate.py
```

CLIP và CLIP4Clip lấy 12 frame; LanguageBind và X-CLIP lấy 8 frame. Các feature files nằm trong `MSVD_data/msvd_evaluate/features/`; kết quả JSON nằm trong `MSVD_data/msvd_evaluate/results/`. Baseline evaluators cũng lưu timing encode/scoring và average/query.

### Kết quả baseline ghi nhận (t2v)

27.763 captions được truy vấn trên 670 video test. Thời gian không gồm tải model:

| Baseline | Variant | R@1 | R@5 | R@10 | MRR | MdR | MeanR | Tổng | Giây/query |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CLIP | Zero-shot | 37.23% | 63.96% | 73.57% | 0.4946 | 3.0 | 20.07 | 5.431s | 0.0002 |
| CLIP4Clip | Fine-tuned | 45.48% | 74.69% | 83.60% | 0.5853 | 2.0 | 10.70 | 5.395s | 0.0002 |
| LanguageBind | Base | 54.46% | 80.39% | 87.76% | 0.6607 | 1.0 | 9.53 | 7.443s | 0.0003 |
| X-CLIP | Fine-tuned | 38.27% | 69.87% | 79.98% | 0.5241 | 2.0 | 14.13 | 22.533s | 0.0008 |

Các số liệu này là các lần chạy đã ghi nhận; tốc độ phụ thuộc thiết bị, batch size và cache.

## 7. Fine-tuning và so sánh

Fine-tuning dùng train/validation, không dùng test để chọn checkpoint. Mỗi epoch lấy một caption ngẫu nhiên/video, dùng symmetric InfoNCE, đánh giá validation và lưu checkpoint có validation t2v R@1 tốt nhất. Frame cache được lưu trong `msvd_evaluate/cache/`. Các model fine-tuned là CLIP4Clip, LanguageBind (LoRA) và X-CLIP.

Ví dụ fine-tune CLIP4Clip và đánh giá checkpoint:

```powershell
python .\MSVD_data\msvd_evaluate\clip4clip\clip4clip_finetune.py
python .\MSVD_data\msvd_evaluate\clip4clip\clip4clip_processing.py --checkpoint .\MSVD_data\msvd_evaluate\checkpoints\clip4clip_msvd
python .\MSVD_data\msvd_evaluate\clip4clip\clip4clip_evaluate.py --checkpoint .\MSVD_data\msvd_evaluate\checkpoints\clip4clip_msvd
```

Tương tự, dùng thư mục `languagebind/` với checkpoint `languagebind_msvd` hoặc `xclip/` với checkpoint `xclip_msvd`. Processing và evaluation phải nhận cùng checkpoint để video features và text encoder khớp model.

So sánh các file kết quả baseline đã tồn tại với Qwen:

```powershell
python .\MSVD_data\msvd_evaluate\compare.py
```

`compare.py` in t2v/v2t cho các JSON hiện có, bỏ qua file chưa được tạo, cảnh báo nếu số candidate khác nhau và ghi `msvd_evaluate/results/comparison.json`.

## Lưu ý vận hành

- Nếu đổi video/model/frame sampling, tạo lại feature/index tương ứng. Không ghép feature và checkpoint khác model.
- Qwen index và metadata phải cùng row order; baseline `.npz` lưu `video_ids` cạnh feature để căn chỉnh.
- OCR/audio metadata dùng được chung cho Qwen evaluator; hiện audio transcript rỗng nên không tác động fusion.
- Kiểm tra log `[SKIP]`/số video đã encode nếu video hỏng hoặc thiếu.
- Video, model checkpoints, FAISS/features và kết quả có thể cần tải/tạo lại; tuân thủ giấy phép của dataset và model.
