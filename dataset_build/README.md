# Dataset Build

Scripts for preparing a Vietnamese video-retrieval dataset, generating ASR/OCR
annotations and search queries, building a video index, and evaluating retrieval.

## Folder layout

```text
dataset_build/
  preparation/
    tsv/           # Candidate lists, source metadata, and download URLs
  processing/
    json/          # Clip metadata, annotations, embeddings, and FAISS index
  evaluate/
    results/       # Evaluation reports, caches, and sampled frames (generated)
  raw/             # Downloaded source videos (local, ignored by Git)
  clips/           # Cut clips (local, ignored by Git)
  requirements.txt
```

Run the commands below from the repository root (`do an`). Shared paths are
defined in `dataset_build/paths.py`, rather than relative to each script.

## Requirements

- Python dependencies:

  ```powershell
  python -m pip install -r dataset_build\requirements.txt
  ```

- FFmpeg and FFprobe on `PATH` for downloading/remuxing, cutting, and OCR frame
  extraction.
- A CUDA-compatible PyTorch installation and NVIDIA GPU for GPU-based ASR,
  embedding, reranking, and OCR.
- Docker Compose and NVIDIA Container Toolkit for the OCR containers.

PaddleOCR and VietOCR are installed in the OCR Docker images rather than the
main Python environment. Model checkpoints are downloaded locally on first use.

## Pipeline

### 1. Filter candidate videos

Input files are in `dataset_build\preparation\tsv\`:
`candidates.tsv` and `meta_check.tsv`. The script writes the filtered
`sources.tsv` and rejected rows with reasons to `removed.tsv`.

```powershell
python -m dataset_build.preparation.filter_candidates
```

### 2. Download source videos

Put one video URL per line in `dataset_build\preparation\tsv\urls.txt`.
Downloads go to `dataset_build\raw\<video_id>.mp4`; existing videos are skipped.
The video IDs must match those in `sources.tsv`.

```powershell
python -m dataset_build.preparation.down_load --limit 3
python -m dataset_build.preparation.down_load
```

### 3. Cut clips

The cutter reads `preparation\tsv\sources.tsv` and matching source videos from
`raw\`. It writes video clips to `clips\` and their metadata to
`processing\json\clips.json`.

```powershell
python -m dataset_build.preparation.cut_clips --dry-run
python -m dataset_build.preparation.cut_clips --limit 3
python -m dataset_build.preparation.cut_clips
```

### 4. Generate ASR and OCR annotations

ASR writes `processing\json\drafts_asr.json`:

```powershell
python -m dataset_build.processing.draft_asr --limit 5
python -m dataset_build.processing.draft_asr
```

OCR runs in Docker. Build the base image before either OCR service:

```powershell
docker compose -f dataset_build\processing\docker-compose.ocr.yml build ocr-vn
docker compose -f dataset_build\processing\docker-compose.ocr.yml run --rm ocr-vn python -m dataset_build.processing.draft_ocr --limit 5
docker compose -f dataset_build\processing\docker-compose.ocr.yml run --rm ocr-vn
```

The `ocr-vn` service writes `processing\json\drafts_ocr.json`. The alternate
VietOCR service writes `processing\json\drafts_ocr_vietocr.json`:

```powershell
docker compose -f dataset_build\processing\docker-compose.ocr.yml build ocr-vietocr
docker compose -f dataset_build\processing\docker-compose.ocr.yml run --rm ocr-vietocr python -m dataset_build.processing.draft_ocr_vietocr --limit 5
docker compose -f dataset_build\processing\docker-compose.ocr.yml run --rm ocr-vietocr
```

### 5. Merge annotations and generate search queries

By default, merging uses the VietOCR output. To use the PaddleOCR output, pass
its path with `--ocr-json`.

```powershell
python -m dataset_build.processing.merge_drafts
python -m dataset_build.processing.merge_drafts --ocr-json dataset_build\processing\json\drafts_ocr.json
python -m dataset_build.processing.draft_queries --local --limit 5
python -m dataset_build.processing.draft_queries --local
```

Generated query drafts are saved to `evaluate\drafts_queries.json`. Review them
before evaluation. API-based generation reads its key from an environment
variable; do not put API keys in source files or commit them.

### 6. Build the video index

`video_processing` reads clips from `clips\` and metadata from
`processing\json\clips.json`. Embeddings, the FAISS index, and index metadata
are written to `processing\json\`.

```powershell
python -m dataset_build.processing.video_processing --limit 5
python -m dataset_build.processing.video_processing
```

### 7. Evaluate retrieval and rerankers

Evaluation reads query drafts from `evaluate\drafts_queries.json`, annotations
and index files from `processing\json\`, and writes reports/caches to
`evaluate\results\`.

```powershell
python -m dataset_build.evaluate.evaluate_queries
python -m dataset_build.evaluate.evaluate_rankers --limit 20
python -m dataset_build.evaluate.evaluate_rankers --reranker video --topk 15 --limit 20
python -m dataset_build.evaluate.evaluate_rankers --reranker video --topk 15 --limit 20 --alphas 0.5 --fps 0.5 --max-frames 8 --frame-size 448 --max-video-tokens 256
```

Run the full index build before a full evaluation. Video reranking requires
CUDA-enabled PyTorch and sufficient GPU memory.

## Kết quả đánh giá hiện có

Đánh giá toàn bộ 1.550 clip bằng các nguồn VLM, OCR và ASR. Mọi giá trị R@1,
R@5 và R@10 trong bảng dưới đây được tính theo phần trăm.

| Phương pháp | R@1 | R@5 | R@10 | MRR | Median Rank |
|---|---:|---:|---:|---:|---:|
| VLM only | 28.19 | 54.45 | 66.58 | 40.72 | 4.0 |
| OCR only | 31.35 | 40.97 | 45.35 | 36.33 | 22.0 |
| ASR only | 41.74 | 50.13 | 53.42 | 46.05 | 5.0 |
| VLM + OCR bonus | 34.26 | 62.90 | 73.94 | 47.52 | 3.0 |
| VLM + ASR bonus | 39.42 | 67.48 | 78.65 | 52.39 | 2.0 |
| VLM + OCR + ASR bonus | 41.29 | 70.19 | 80.84 | 54.03 | 2.0 |
| VLM + OCR + ASR RRF | 20.77 | 50.06 | 67.23 | 34.94 | 5.0 |

Cơ chế additive bonus cho kết quả tốt nhất trong cấu hình hiện tại. Fusion
OCR/ASR bằng Reciprocal Rank Fusion (RRF) thấp hơn cả fusion bonus và các
biến thể VLM+ASR/VLM+OCR.

## Main scripts

| Script | Purpose |
| --- | --- |
| `preparation/filter_candidates.py` | Filter candidates and record removal reasons |
| `preparation/down_load.py` | Download source videos listed in `preparation/tsv/urls.txt` |
| `preparation/cut_clips.py` | Cut source videos into clips |
| `processing/draft_asr.py` | Generate Vietnamese speech transcripts |
| `processing/draft_ocr.py` | Generate OCR drafts with PaddleOCR |
| `processing/draft_ocr_vietocr.py` | Detect text with PaddleOCR and recognize it with VietOCR |
| `processing/merge_drafts.py` | Combine clip metadata, ASR, and OCR |
| `processing/draft_queries.py` | Generate candidate search queries |
| `processing/video_processing.py` | Build video embeddings and a FAISS index |
| `evaluate/evaluate_queries.py` | Evaluate retrieval and OCR/ASR scoring |
| `evaluate/evaluate_rankers.py` | Evaluate second-stage text/video rerankers |

## Data and version control

`raw\`, `clips\`, generated files in `processing\json\`, generated query drafts,
and `evaluate\results\` are local inputs or reproducible outputs and are ignored
by Git. Keep them backed up separately if needed. Do not upload source videos
unless you have the rights and permission to redistribute them.
