# Dataset Build

Pipeline chuẩn bị bộ dữ liệu video tiếng Việt và xây dựng hệ thống truy hồi
text-to-video. Pipeline gồm lọc và tải video nguồn, cắt clip, tạo bản nháp ASR/OCR,
sinh query, tạo vector video và đánh giá các phương pháp truy hồi.

## Cấu trúc thư mục

```text
dataset_build/
├── preparation/
│   ├── tsv/                 # Danh sách ứng viên, metadata, URL và kết quả lọc
│   ├── filter_candidates.py
│   ├── down_load.py
│   └── cut_clips.py
├── processing/
│   ├── json/                 # Metadata, ASR/OCR, embedding và FAISS index
│   ├── draft_asr.py
│   ├── draft_ocr.py
│   ├── draft_ocr_vietocr.py
│   ├── merge_drafts.py
│   ├── draft_queries.py
│   ├── video_processing.py   # Qwen3-VL video embedding
│   └── video_processing_v2.py # CLIP multilingual frame pooling
├── evaluate/
│   ├── drafts_queries.json   # Query đã sinh/duyệt
│   └── results/              # Báo cáo và cache do đánh giá tạo ra
├── raw/                      # Video nguồn đã tải
├── clips/                    # Các clip đã cắt
└── requirements.txt
```

`raw/`, `clips/` và phần lớn dữ liệu trong `processing/json/` là dữ liệu cục bộ,
có thể lớn và không được quản lý như mã nguồn. Các đường dẫn dùng chung được
khai báo trong `paths.py`.

## Môi trường chạy

Các lệnh dưới đây chạy trong PowerShell từ thư mục `demo`, tức thư mục cha của
package `dataset_build`:

```powershell
Set-Location C:\Users\ADMIN\Desktop\tan\demo
```

Cài dependencies cho các script Python:

```powershell
python -m pip install -r dataset_build\requirements.txt
```

FFmpeg và FFprobe cần có trong `PATH` để cắt video. ASR mặc định chạy
`faster-whisper` trên CUDA với model `large-v3`; cần cài PyTorch/CUDA phù hợp với
máy. Các script embedding Qwen cần Sentence Transformers, Transformers,
`qwen-vl-utils`, Accelerate và FAISS. Model được tải ở lần chạy đầu tiên.

OCR có hai script: `draft_ocr.py` dùng EasyOCR trong môi trường Python;
`draft_ocr_vietocr.py` dùng PaddleOCR để tìm vùng chữ và VietOCR để nhận dạng.
Compose OCR nằm ở `processing/docker-compose.ocr.yml`. Compose hiện tham chiếu
`demo/Dockerfile.ocr`; cần có Dockerfile nền đó trước khi build các service.
Service VietOCR dùng thêm `processing/Dockerfile.ocr-vietocr` và phụ thuộc image
nền OCR. Muốn chạy GPU trong Docker cần Docker Compose và NVIDIA Container
Toolkit.

## Quy trình tạo dữ liệu

### 1. Lọc video ứng viên

Input là `preparation/tsv/candidates.tsv` và `meta_check.tsv`. Script loại video
trùng, thiếu metadata, video dọc/Shorts và các mục bị loại thủ công. Kết quả là
`sources.tsv` và `removed.tsv`.

```powershell
python -m dataset_build.preparation.filter_candidates
```

### 2. Tải video nguồn

Mặc định downloader đọc URL từ `preparation/tsv/url1.txt` và lưu vào `raw/`.
Video đã tồn tại được bỏ qua. Có thể chỉ định danh sách URL hoặc thư mục đích:

```powershell
python -m dataset_build.preparation.down_load --limit 3
python -m dataset_build.preparation.down_load
python -m dataset_build.preparation.down_load --urls dataset_build\preparation\tsv\urls.txt
```

### 3. Cắt clip

`cut_clips.py` dùng `sources.tsv` và các file `raw/<source_id>.mp4`. Cấu hình
trong script mặc định cắt clip 20 giây, tối đa 5 clip mỗi video nguồn, bỏ phần
đầu/cuối và giảm chiều cao tối đa xuống 480 px. Clip được lưu ở `clips/`; metadata
được ghi vào `processing/json/clips.json`. Clip đã có sẽ được bỏ qua.

```powershell
python -m dataset_build.preparation.cut_clips --dry-run
python -m dataset_build.preparation.cut_clips --limit 3
python -m dataset_build.preparation.cut_clips
```

### 4. Tạo ASR

ASR mặc định dùng Faster-Whisper `large-v3`, CUDA, `float16`, beam size 5. Kết quả
được lưu tại `processing/json/drafts_asr.json`; script lưu định kỳ và bỏ qua video
đã có khi chạy tiếp.

```powershell
python -m dataset_build.processing.draft_asr --limit 5
python -m dataset_build.processing.draft_asr
```

Có thể chọn model nhẹ hơn hoặc giảm beam size:

```powershell
python -m dataset_build.processing.draft_asr --model small --beam-size 1
```

Thêm `--overwrite` nếu muốn tạo lại toàn bộ kết quả hiện có.

### 5. Tạo OCR

Bản EasyOCR chạy trong môi trường Python có cài EasyOCR:

```powershell
python -m dataset_build.processing.draft_ocr --limit 5
python -m dataset_build.processing.draft_ocr
```

Kết quả mặc định là `processing/json/drafts_ocr.json`. Có thể dùng `--cpu`,
`--output <file>` hoặc `--overwrite`.

Bản nhận dạng tiếng Việt bằng VietOCR chạy qua Docker Compose. Compose cần
`demo/Dockerfile.ocr` làm image nền như mô tả ở phần môi trường:

```powershell
docker compose -f dataset_build\processing\docker-compose.ocr.yml build ocr-vn
docker compose -f dataset_build\processing\docker-compose.ocr.yml build ocr-vietocr
docker compose -f dataset_build\processing\docker-compose.ocr.yml run --rm ocr-vietocr python -m dataset_build.processing.draft_ocr_vietocr --limit 5
docker compose -f dataset_build\processing\docker-compose.ocr.yml run --rm ocr-vietocr
```

VietOCR ghi `processing/json/drafts_ocr_vietocr.json`. Có thể chọn model bằng
`--model vgg_transformer` hoặc `--model vgg_seq2seq`; `--beamsearch` tăng độ
chính xác nhưng chậm hơn. Dùng `--output <file>` để đổi đường dẫn đầu ra.

### 6. Gộp annotation và sinh query

`merge_drafts.py` ghép metadata clip với ASR/OCR, lọc một số dòng OCR lặp hoặc
logo kênh, rồi ghi `processing/json/drafts.json`. Mặc định script đọc OCR từ
`drafts_ocr.json`; dùng `--ocr-json` để chọn file khác:

```powershell
python -m dataset_build.processing.merge_drafts
python -m dataset_build.processing.merge_drafts --ocr-json dataset_build\processing\json\drafts_ocr_vietocr.json
```

`draft_queries.py` tạo query dựa trên annotation, tiêu đề và các frame clip.
Query được lưu ở `evaluate/drafts_queries.json`; hãy xem lại trước khi đánh giá.
Script hỗ trợ model local, API tương thích OpenAI và endpoint tương thích khác:

```powershell
python -m dataset_build.processing.draft_queries --local --limit 5
python -m dataset_build.processing.draft_queries --local
python -m dataset_build.processing.draft_queries --model gpt-4o-mini --limit 5
```

API key được đọc từ biến môi trường, mặc định `OPENAI_API_KEY`. Không ghi key vào
source code. `--dry-run` in prompt mẫu; `--overwrite` tạo lại query đã có.

### 7. Tạo index video

#### Qwen3-VL

`video_processing.py` mã hóa clip bằng `Qwen/Qwen3-VL-Embedding-2B`, truncate
vector xuống 768 chiều, chuẩn hóa L2 và tạo FAISS `IndexFlatIP`. Kết quả cùng
metadata được ghi vào `processing/json/`:

- `index_qwen3vl_768.faiss`
- `embeddings_768.npy`
- `metadata_qwen3vl.json`

```powershell
python -m dataset_build.processing.video_processing --limit 5
python -m dataset_build.processing.video_processing
```

Script lấy frame bằng OpenCV trước khi mã hóa để tránh lỗi chỉ số frame của
TorchCodec. `--limit` dùng để kiểm tra một phần dữ liệu trước khi chạy toàn bộ.

#### CLIP multilingual

`video_processing_v2.py` lấy mẫu frame, mã hóa ảnh bằng CLIP ViT-B/32 và pooling
vector theo clip. Text encoder multilingual được căn chỉnh với image encoder.
Các file đầu ra riêng, không ghi đè index Qwen:

- `index_clip_vit_b32_multilingual.faiss`
- `embeddings_clip_vit_b32_multilingual.npy`
- `metadata_clip_vit_b32_multilingual.json`

```powershell
python -m dataset_build.processing.video_processing_v2 --limit 5
python -m dataset_build.processing.video_processing_v2
```

### 8. Đánh giá truy hồi

Đánh giá dùng `evaluate/drafts_queries.json`, index tương ứng, và OCR/ASR trong
`processing/json/`. Báo cáo JSON và cache được ghi vào `evaluate/results/`.

Đánh giá index Qwen:

```powershell
python -m dataset_build.evaluate.evaluate_queries
```

Đánh giá index CLIP:

```powershell
python -m dataset_build.evaluate.evaluate_queries_v2 --w-clip 1.0 --w-ocr 0.3 --w-asr 0.3
```

Đánh giá reranker trên tập query mẫu:

```powershell
python -m dataset_build.evaluate.evaluate_rankers --limit 20
python -m dataset_build.evaluate.evaluate_rankers --reranker text --topk 20 --limit 20
python -m dataset_build.evaluate.evaluate_rankers --reranker video --topk 15 --limit 20 --fps 0.5 --max-frames 8 --frame-size 448 --max-video-tokens 256
```

`evaluate_rankers.py` có các tùy chọn `--fps`, `--max-frames`, `--frame-size` và
`--max-video-tokens` cho video reranker. Text reranker dùng BGE; video reranker
dùng Qwen3-VL. Với CLIP làm truy hồi bước đầu, dùng `ranker_b32.py`:

```powershell
python -m dataset_build.evaluate.ranker_b32 --limit 20
python -m dataset_build.evaluate.ranker_b32 --reranker text --topk 20
python -m dataset_build.evaluate.ranker_b32 --reranker video --topk 15 --limit 20
```

### 9. Kết quả tham khảo hiện tại

Các bảng dưới đây là kết quả đã ghi nhận trên 1.570 query. R@1, R@5 và R@10 là
phần trăm; MRR cũng hiển thị theo phần trăm. MedR là median rank, càng thấp càng
tốt.

#### Qwen3-VL

| Phương pháp | R@1 | R@5 | R@10 | MRR | MedR |
|---|---:|---:|---:|---:|---:|
| VLM only | 23.57 | 50.70 | 62.80 | 36.61 | 5.0 |
| VLM + OCR bonus | 32.48 | 61.97 | 73.63 | 45.89 | 3.0 |
| VLM + ASR bonus | 35.41 | 62.93 | 73.31 | 48.38 | 3.0 |
| VLM + OCR + ASR bonus | 39.17 | 68.73 | 79.17 | 52.53 | 2.0 |
| VLM + OCR + ASR RRF | 20.89 | 49.43 | 65.86 | 34.28 | 6.0 |

Additive bonus với cả ba nguồn đạt MRR, R@5 và R@10 cao nhất trong lần đánh giá
này; ASR only đạt R@1 cao nhất. Thời gian: 60.846 giây tổng, 0.0388 giây/query.

#### Video reranking trên Qwen retrieval

Thử nghiệm trên 1.570 query, rerank tối đa 15 ứng viên/video; ground-truth nằm
trong top-15 ban đầu ở 83,8% query.
Query evaluation time: 4578.139s total | 2.9160s/query average

| Phương pháp | R@1 | R@5 | R@10 | MRR | MedR |
|---|---:|---:|---:|---:|---:|
| VLM only | 23.57 | 50.70 | 62.80 | 36.61 | 5.0 |
| VLM + OCR + ASR (bonus) | 39.17 | 68.73 | 79.17 | 52.53 | 2.0 |
| Rerank top-15 (video only) | 41.27 | 67.96 | 77.96 | 53.54 | 2.0 |
| Rerank top-15 (video, alpha=0.3) | 42.36 | 72.93 | 81.02 | 55.92 | 2.0 |
| Rerank top-15 (video, alpha=0.5) | **46.18** | **73.57** | **81.08** | **58.53** | 2.0 |
| Rerank top-15 (video, alpha=0.6) | 46.11 | 73.38 | 80.96 | 58.34 | 2.0 |
| Rerank top-15 (video, alpha=0.7) | 46.11 | 72.42 | 80.45 | 58.00 | 2.0 |
| Rerank top-15 (video, alpha=0.8) | 45.35 | 70.89 | 79.94 | 57.12 | 2.0 |
| Rerank top-15 (video, alpha=0.9) | 43.38 | 69.30 | 79.04 | 55.40 | 2.0 |
| Rerank top-15 (video, alpha=1.0) | 39.11 | 65.10 | 76.75 | 51.65 | 2.0 |

Alpha 0,5 đạt kết quả tốt nhất trong lần quét này

#### Video reranker lượng tử hóa 4-bit

Checkpoint `quantization/qwen3-vl-reranker-2b-4bit-retry2` dùng bitsandbytes NF4
(4-bit, double quantization, tính toán bằng bfloat16). Chạy đánh giá bằng
`python -m dataset_build.evaluate.evaluate_rankers_2 --reranker video --topk 15 --fps 0.5 --max-frames 8 --frame-size 448 --max-video-tokens 256`.
Kết quả trên cùng 1.570 query và 430 clip; ground truth có trong Top-15 của bước
truy hồi đầu ở 83,8% query. Các hàng VLM và bonus là mốc truy hồi trước rerank.

| Phương pháp | R@1 | R@5 | R@10 | MRR | MedR |
|---|---:|---:|---:|---:|---:|
| VLM only | 23.57 | 50.70 | 62.80 | 36.61 | 5.0 |
| VLM + OCR + ASR (bonus) | 39.17 | 68.73 | 79.17 | 52.53 | 2.0 |
| Rerank top-15 (video only) | 37.90 | 66.69 | 77.83 | 50.86 | 3.0 |
| Rerank top-15 (video, alpha=0.3) | 42.68 | 72.87 | **81.08** | 55.95 | 2.0 |
| Rerank top-15 (video, alpha=0.5) | 44.65 | **73.57** | 81.02 | 57.43 | 2.0 |
| Rerank top-15 (video, alpha=0.6) | **45.73** | 73.06 | 80.38 | **57.91** | 2.0 |
| Rerank top-15 (video, alpha=0.7) | 44.71 | 72.42 | 80.32 | 57.01 | 2.0 |
| Rerank top-15 (video, alpha=0.8) | 43.06 | 71.08 | 79.68 | 55.57 | 2.0 |
| Rerank top-15 (video, alpha=0.9) | 40.51 | 69.43 | 78.98 | 53.22 | 2.0 |
| Rerank top-15 (video, alpha=1.0) | 36.24 | 64.14 | 76.69 | 48.96 | 3.0 |

Trong lần quét này, alpha=0,6 cho R@1 cao nhất: 45,73%, cao hơn bonus
6,56 điểm phần trăm và thấp hơn 0,45 điểm phần trăm so với R@1 tốt nhất của
bản gốc ở alpha=0,5 (46,18%). Thời gian đánh giá truy vấn của lần chạy 4-bit:
7.139,84 giây tổng, trung bình 4,55 giây/query. Đây là thời gian của evaluator,
không phải độ trễ đầu cuối của demo; chưa thể kết luận bản 4-bit nhanh hay chậm
hơn bản gốc nếu điều kiện chạy và trạng thái cache khác nhau. Kết quả đầy đủ:
`evaluate/results/qwen3-vl-reranker-2b-4bit/eval_rerank_results.json`.

#### CLIP multilingual ViT-B/32

| Phương pháp | R@1 | R@5 | R@10 | MRR | MedR |
|---|---:|---:|---:|---:|---:|
| CLIP only | 11.66 | 29.17 | 39.30 | 20.82 | 18.0 |
| CLIP + OCR bonus | 25.03 | 45.41 | 56.18 | 35.29 | 7.0 |
| CLIP + ASR bonus | 27.52 | 47.45 | 56.56 | 37.25 | 7.0 |
| CLIP + OCR + ASR bonus | 30.57 | 51.40 | 62.42 | 41.29 | 5.0 |
| CLIP + OCR + ASR RRF | 14.78 | 38.92 | 50.51 | 26.78 | 10.0 |

Additive bonus với cả ba nguồn đạt MRR, R@5 và R@10 cao nhất; ASR only đạt R@1
cao nhất. Thời gian: 11.658 giây tổng, 0.0074 giây/query.

## Script chính

| Script | Chức năng |
|---|---|
| `preparation/filter_candidates.py` | Lọc danh sách video ứng viên |
| `preparation/down_load.py` | Tải video nguồn bằng yt-dlp |
| `preparation/cut_clips.py` | Cắt clip và ghi metadata |
| `processing/draft_asr.py` | Tạo transcript tiếng Việt bằng Faster-Whisper |
| `processing/draft_ocr.py` | Tạo OCR bằng EasyOCR |
| `processing/draft_ocr_vietocr.py` | PaddleOCR detection kết hợp VietOCR recognition |
| `processing/merge_drafts.py` | Gộp clip metadata, ASR và OCR |
| `processing/draft_queries.py` | Sinh query nháp |
| `processing/video_processing.py` | Tạo Qwen3-VL video index |
| `processing/video_processing_v2.py` | Tạo CLIP multilingual video index |
| `evaluate/evaluate_queries.py` | Đánh giá truy hồi trên Qwen index |
| `evaluate/evaluate_queries_v2.py` | Đánh giá truy hồi trên CLIP index |
| `evaluate/evaluate_rankers.py` | Đánh giá reranker với Qwen retrieval |
| `evaluate/ranker_b32.py` | Đánh giá reranker với CLIP retrieval |

## Lưu ý dữ liệu

Các video nguồn có thể chịu bản quyền và thường không được commit. Hãy lưu bản
sao riêng của `raw/`, `clips/`, annotation và index nếu chúng cần được giữ lại.
Query sinh tự động là bản nháp; cần duyệt trước khi dùng làm ground truth đánh giá.
