# TextVR Dataset Pipeline

Thu muc nay chua du lieu, ma metadata va cac script xu ly cho dataset TextVR. Pipeline ho tro embed video bang Qwen3-VL, trich OCR tu tung frame bang PaddleOCR, transcription bang Faster-Whisper va danh gia retrieval bang FAISS.

## Cau truc thu muc

```text
TextVR_data/
|-- TextVR_train.json
|-- TextVR_test.json
|-- Video/
|   |-- train/
|   `-- test/
|-- Kwai_VideoOCR/
|   |-- ocr.json
|   `-- <category>/<clip>.json
|-- prepare/
|   `-- download_textvr.py
|-- processing/
|   |-- video_processing.py
|   |-- ocr_processing.py
|   |-- audio_processing.py
|   |-- Dockerfile.ocr
|   |-- docker-compose.ocr.yml
|   |-- requirements-ocr.txt
|   `-- data/
|       |-- index_textVR.faiss
|       |-- metadata_textVR.json
|       |-- metadata_textvr_ocr.json
|       |-- metadata_textvr_ocr_2.json
|       `-- metadata_textvr_audio.json
|-- evaluate/
|   `-- evaluation_textVR_full.py
`-- evaluation_textVR_full_results.json
```

## Du lieu co san

- `TextVR_train.json`: annotation cua tap train.
- `TextVR_test.json`: annotation cua tap test.
- `Video/train`: clip video train.
- `Video/test`: clip video test.
- `Kwai_VideoOCR/ocr.json`: OCR tong hop duoc cung theo ban goc.
- `Kwai_VideoOCR/<category>/<clip>.json`: OCR chi tiet theo tung clip, kem text, box va thong tin frame.
- `evaluation_textVR_full_results.json`: ket qua evaluation da luu tru.

Moi annotation test co:

- `path`: duong dan hoac ten clip.
- `captions_info`: caption dung lam truy van.
- `videos_info.split`: train hoac test.
- `videos_info.Kwai_OCR`: duong dan OCR tuong ung.

Chu y: OCR goc la du lieu sidecar JSON, khong duoc nhung vao ben trong file `.mp4`.

## Tai dataset

Cai `gdown`:

```powershell
python -m pip install gdown
```

Tai va giai nen archive chinh thuc:

```powershell
cd "C:\Users\ADMIN\Desktop\do an"
python TextVR_data\prepare\download_textvr.py
```

Chon thu muc xuat:

```powershell
python TextVR_data\prepare\download_textvr.py --output-dir "C:\duong-dan\TextVR_data"
```

Ghi de file da ton tai:

```powershell
python TextVR_data\prepare\download_textvr.py --overwrite
```

Archive chinh thuc khoang 5.4 GB. Script tai ca video, OCR va annotation; annotation test cung duoc tai rieng neu archive khong co san file nay.

## Video embedding

[video_processing.py](processing/video_processing.py) embed clip test bang `Qwen/Qwen3-VL-Embedding-2B`, sau do luu FAISS va metadata.

Mac dinh:

- Input: `Video/test`
- Index: `processing/data/index_textVR.faiss`
- Metadata: `processing/data/metadata_textVR.json`
- Video FPS lay mau: 1
- So frame toi da: 48
- Kich thuoc embedding: 768
- Batch size: 1

Chay:

```powershell
cd "C:\Users\ADMIN\Desktop\do an\TextVR_data"
python processing\video_processing.py
```

De xu ly tap train, doi trong [video_processing.py](processing/video_processing.py):

```python
CLIPS_DIR = PROJECT_DIR / "Video" / "train"
```

Neu GPU VRAM kha 6 GB, giu `BATCH_SIZE = 1` va `VIDEO_MAX_FRAMES = 48`.

## OCR

[ocr_processing.py](processing/ocr_processing.py) dung PaddleOCR english tren 4 frame lay mau cho moi clip.

Mac dinh:

- Input: `Video/test`
- Output: `processing/data/metadata_textvr_ocr.json`
- Moi entry co `video_id`, `video`, `ocr` va `ocr_phrases`
- Moi item trong `ocr_phrases` co `text` va `score`

### OCR bang Docker GPU

Khoi dong Docker Desktop va kich hoat NVIDIA GPU.

Build image:

```powershell
cd "C:\Users\ADMIN\Desktop\do an\TextVR_data\processing"
docker compose -f docker-compose.ocr.yml build
```

Chay OCR:

```powershell
docker compose -f docker-compose.ocr.yml run --rm ocr
```

Script tu dong resume va ghi checkpoint moi 100 clip. Output duoc mount ra `TextVR_data/processing/data`.

Neu can OCR tap train, doi trong [ocr_processing.py](processing/ocr_processing.py):

```python
CLIPS_DIR = PROJECT_DIR / "Video" / "train"
```

### OCR CPU

Neu khong co GPU, build base Paddle CPU va tat GPU trong script:

```powershell
docker build `
  -f Dockerfile.ocr `
  --build-arg BASE_IMAGE=paddlepaddle/paddle:2.6.1 `
  -t textvr-ocr-cpu .
```

Sau do doi:

```python
use_gpu=True
```

thanh:

```python
use_gpu=False
```

Trong `get_ocr_engine()`.

## Audio va speech

[audio_processing.py](processing/audio_processing.py) giai ma audio truc tiep, transcribe bang Faster-Whisper va luu tung cau kem timestamp.

Mac dinh:

- Input: `Video/test`
- Language: English
- Model: `small`
- Output: `processing/data/metadata_textvr_audio.json`

Chay native voi GPU CUDA:

```powershell
cd "C:\Users\ADMIN\Desktop\do an\TextVR_data"
python processing\audio_processing.py
```

Output co cac truong:

- `audio`: transcript noi toan bo clip.
- `audio_phrases`: danh sach `{text, score, start, end}`.
- Clip khong co audio hoac khong co speech van co entry voi `audio=""` va `audio_phrases=[]`.

Audio script hien chua co Docker Compose rieng.

## Danh gia retrieval

[evaluation_textVR_full.py](evaluate/evaluation_textVR_full.py) danh gia VLM, OCR, ASR va cac bien the fusion:

- VLM: cosine similarity giua query embedding va FAISS video embedding.
- OCR: BM25 tren text OCR.
- ASR: BM25 tren transcript giọng nói.
- `vlm_ocr`: VLM + OCR confidence bonus.
- `vlm_asr`: VLM + ASR confidence bonus.
- `fusion`: VLM + OCR + ASR confidence bonus.

Mac dinh doc annotation va cac file trong `processing/data`:

- `TextVR_test.json`
- `index_textVR.faiss`
- `metadata_textVR.json`
- OCR: `metadata_textvr_ocr_2.json`
- ASR: `metadata_textvr_audio.json`

Chay day du:

```powershell
cd "C:\Users\ADMIN\Desktop\tan\TextVR_data"
python evaluate\evaluation_textVR_full.py
```

Chay nhanh 50 query:

```powershell
python evaluate\evaluation_textVR_full.py --limit 50 --batch-size 4
```

Chi dinh file OCR tu tao bang pipeline:

```powershell
python evaluate\evaluation_textVR_full.py `
  --ocr "C:\Users\ADMIN\Desktop\tan\TextVR_data\processing\data\metadata_textvr_ocr.json" `
  --audio "C:\Users\ADMIN\Desktop\tan\TextVR_data\processing\data\metadata_textvr_audio.json"
```

Tuy chinh rieng trong so OCR va ASR:

```powershell
python evaluate\evaluation_textVR_full.py `
  --ocr-bonus-weight 0.2 `
  --asr-bonus-weight 0.2 `
  --ocr-min-score 1 `
  --asr-min-score 1
```

Ket qua mac dinh:

```text
TextVR_data/evaluation_textVR_full_results.json
```

Metrics bao gom R@1, R@5, R@10, MRR, Median Rank, Mean Rank va ket qua theo tung category.

Ket qua hien co tren 2727 query va 2727 candidate video:

| Phuong phap | R@1 | R@5 | R@10 | MRR | Median Rank | Mean Rank |
|---|---:|---:|---:|---:|---:|---:|
| VLM | 27.50% | 44.48% | 61.50% | 0.3695 | 4.0 | 36.13 |
| OCR | 20.50% | 33.48% | 38.47% | 0.2632 | 60.0 | 1295.78 |
| ASR | 0.00% | 0.00% | 0.00% | 0.0000 | 0.0 | 0.00 |
| VLM+OCR | 35.35% | 54.82% | 62.49% | 0.4475 | 4.0 | 114.64 |
| VLM+ASR | 27.50% | 44.48% | 61.50% | 0.3691 | 4.0 | 114.57 |
| VLM+OCR+ASR | 35.35% | 54.82% | 62.49% | 0.4475 | 4.0 | 114.64 |

Trong ket qua hien tai, ASR metadata khong co transcript nen dong ASR va `vlm_asr` khong mang lai gia tri. `vlm_ocr` va `fusion` cung cho ket qua giong nhau vi ASR khong co bonus kha dung.

![TextVR retrieval metrics](image/Screenshot%202026-12-11%20230921.png)

## Luong su dung khuyen nghi

1. Tai du lieu bang `prepare/download_textvr.py`.
2. Chay `video_processing.py` de tao FAISS index va VLM metadata.
3. Chay OCR bang Docker de tao `metadata_textvr_ocr.json`.
4. Chay `audio_processing.py` neu can nguon speech.
5. Chay `evaluate/evaluation_textVR_full.py` de so sanh VLM, OCR va fusion.

Tat ca cac script su dung duong dan tuyet doi duoc tinh tu vi tri file script, nen co the chay tu thu muc goc hoac bat ky thu muc nao mien thuc thi Python duoc goi dung ten file.
