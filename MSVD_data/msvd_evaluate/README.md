# MSVD Retrieval Baselines

This folder contains four text-to-video retrieval baselines for the official MSVD test split: CLIP, CLIP4Clip, LanguageBind, and X-CLIP. Each baseline has a video feature extraction step and an evaluator. CLIP4Clip, LanguageBind, and X-CLIP also have MSVD fine-tuning scripts.

Run commands from the repository root (`C:\Users\ADMIN\Desktop\tan`). The scripts resolve default data and output paths from their own file locations.

## Dataset and evaluation protocol

The MSVD official split has 1,200 train videos, 100 validation videos, and 670 test videos. Each video has multiple English captions; the current test annotation contains 27,763 captions.

Evaluation uses all captions by default:

- **t2v**: each caption is a query ranked against the test videos.
- **v2t**: each test video is ranked against all captions, using its best-scoring own caption.

Metrics are R@1, R@5, R@10, MRR, median rank (MdR), and mean rank (MeanR). The evaluators use the same `msvd_common.py` ranking protocol. By default they restrict candidates to videos represented in the Qwen MSVD index when its metadata is present; pass `--all-videos` to disable that restriction. The recorded runs below used all 670 candidates.

## Folder contents

```text
msvd_evaluate/
├── clip/                  # CLIP zero-shot processing/evaluation
├── clip4clip/             # CLIP4Clip processing/evaluation/fine-tuning
├── languagebind/          # LanguageBind model/processing/evaluation/fine-tuning
├── xclip/                 # X-CLIP processing/evaluation/fine-tuning
├── msvd_common.py         # shared dataset, frame, rank, metric and output helpers
├── finetune_common.py     # shared training loop and frame cache
├── clip_encoder.py        # CLIP-family model helpers
├── compare.py             # compare saved baseline results with Qwen results
├── features/              # cached per-video feature arrays
├── results/               # evaluator JSON and comparison.json
├── cache/                 # decoded frames used for fine-tuning
└── checkpoints/            # best validation checkpoints
```

## Setup

Install the repository dependencies from the root. Install a PyTorch build compatible with your CUDA setup first if using an NVIDIA GPU:

```powershell
python -m pip install -r .\MSVD_data\requirements.txt
```

Video processing, feature encoding, and fine-tuning are substantially faster on a supported GPU. CPU may work for some paths but can be very slow and may not support every model/configuration.

## Run zero-shot baselines

Processing computes video features once. Evaluation then encodes captions and scores the feature matrix. Run the processing script before its evaluator.

```powershell
# CLIP (openai/clip-vit-base-patch32), 12 sampled frames
python .\MSVD_data\msvd_evaluate\clip\clip_processing.py
python .\MSVD_data\msvd_evaluate\clip\clip_evaluate.py

# CLIP4Clip (Searchium-ai/clip4clip-webvid150k), 12 frames
python .\MSVD_data\msvd_evaluate\clip4clip\clip4clip_processing.py
python .\MSVD_data\msvd_evaluate\clip4clip\clip4clip_evaluate.py

# LanguageBind (LanguageBind/LanguageBind_Video_FT), 8 frames
python .\MSVD_data\msvd_evaluate\languagebind\languagebind_processing.py
python .\MSVD_data\msvd_evaluate\languagebind\languagebind_evaluate.py

# X-CLIP (microsoft/xclip-base-patch32), 8 frames
python .\MSVD_data\msvd_evaluate\xclip\xclip_processing.py
python .\MSVD_data\msvd_evaluate\xclip\xclip_evaluate.py
```

Video features are saved in `features/` as `.npz` files. They include video IDs and embeddings; X-CLIP also stores patch features because its text representation is conditioned on each candidate video. Evaluators verify that the feature model matches the selected model/checkpoint.

| Baseline | Video model | Frames | Default feature file | Default result file |
|---|---|---:|---|---|
| CLIP | `openai/clip-vit-base-patch32` | 12 | `features/clip_video.npz` | `results/clip_results.json` |
| CLIP4Clip | `Searchium-ai/clip4clip-webvid150k` | 12 | `features/clip4clip_video.npz` | `results/clip4clip_results.json` |
| LanguageBind | `LanguageBind/LanguageBind_Video_FT` | 8 | `features/languagebind_video.npz` | `results/languagebind_results.json` |
| X-CLIP | `microsoft/xclip-base-patch32` | 8 | `features/xclip_video.npz` | `results/xclip_results.json` |

The processing scripts support `--json`, `--video-dir`, `--limit`, and `--output`; frame-based CLIP and CLIP4Clip also support `--frames`. Evaluators support `--json`, `--features`, `--all-videos`, `--batch-size`, and `--output`. X-CLIP additionally supports `--text-chunk` to control captions per prompt-generator scoring call; lower it if memory is limited.

Example quick run:

```powershell
python .\MSVD_data\msvd_evaluate\clip\clip_processing.py --limit 20
python .\MSVD_data\msvd_evaluate\clip\clip_evaluate.py --batch-size 64
```

## Fine-tune on MSVD

CLIP4Clip, LanguageBind, and X-CLIP train on `msvd_train.json` and select the best checkpoint using `msvd_val.json`. The official test split is reserved for final evaluation. Training uses one randomly selected caption per training video per epoch, symmetric text/video InfoNCE, and cached decoded frames in `cache/`. The checkpoint with the best validation t2v R@1 is saved along with `training_log.json`.

Default training settings:

| Model | Frames | Batch | Epochs | Learning rate | Model-specific LR |
|---|---:|---:|---:|---:|---:|
| CLIP4Clip meanP | 12 | 32 | 20 | 1e-6 | same as backbone |
| LanguageBind with LoRA | 8 | 16 | 10 | 1e-4 | 1e-4 |
| X-CLIP | 8 | 32 | 20 | 1e-6 | 1e-5 |

Fine-tune, then build test video features with that exact checkpoint, then evaluate with it. For example:

```powershell
python .\MSVD_data\msvd_evaluate\clip4clip\clip4clip_finetune.py
python .\MSVD_data\msvd_evaluate\clip4clip\clip4clip_processing.py --checkpoint .\MSVD_data\msvd_evaluate\checkpoints\clip4clip_msvd
python .\MSVD_data\msvd_evaluate\clip4clip\clip4clip_evaluate.py --checkpoint .\MSVD_data\msvd_evaluate\checkpoints\clip4clip_msvd
```

Equivalent scripts/checkpoint directories:

- LanguageBind: `languagebind/languagebind_finetune.py`, `languagebind/languagebind_processing.py`, `languagebind/languagebind_evaluate.py`, checkpoint `checkpoints/languagebind_msvd`.
- X-CLIP: `xclip/xclip_finetune.py`, `xclip/xclip_processing.py`, `xclip/xclip_evaluate.py`, checkpoint `checkpoints/xclip_msvd`.

All fine-tuning scripts support shared options including `--output`, `--epochs`, `--batch-size`, `--lr`, `--new-lr`, `--weight-decay`, `--warmup`, `--eval-batch-size`, `--seed`, `--limit`, and `--max-steps-per-epoch`. Use `--limit 64 --epochs 1` for a small smoke run. Gradient checkpointing is enabled by default; `--no-grad-checkpointing` trades memory for speed.

The fine-tuned feature/result files are separate from zero-shot artifacts:

| Model | Feature file with checkpoint | Result file with checkpoint |
|---|---|---|
| CLIP4Clip | `features/clip4clip_ft_video.npz` | `results/clip4clip_ft_results.json` |
| LanguageBind | `features/languagebind_ft_video.npz` | `results/languagebind_ft_results.json` |
| X-CLIP | `features/xclip_ft_video.npz` | `results/xclip_ft_results.json` |

Use the same `--checkpoint` value for processing and evaluation. The evaluator checks the model identifier stored in the feature file and errors if it does not match.

## Result timing

The evaluators that report timing include `timing.encoding_and_scoring_seconds`, `timing.average_seconds_per_query`, and `timing.n_queries` in their result JSON. Terminal output prints total and average time. Timing covers caption encoding and scoring; it starts after model loading. X-CLIP scoring is video-conditioned and can take longer than the other baselines. Timing varies by hardware, batch size, and implementation.

## Recorded text-to-video results

Recorded runs below used all 27,763 captions as queries against 670 test videos. Only t2v metrics are shown. Timings exclude model loading.

| Baseline | Variant | R@1 | R@5 | R@10 | MRR | MdR | MeanR | Total time | Seconds/query |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CLIP | Zero-shot | 37.23% | 63.96% | 73.57% | 0.4946 | 3.0 | 20.07 | 5.431s | 0.0002 |
| CLIP4Clip | Fine-tuned (`clip4clip_msvd`) | 45.48% | 74.69% | 83.60% | 0.5853 | 2.0 | 10.70 | 5.395s | 0.0002 |
| LanguageBind | Base | 54.46% | 80.39% | 87.76% | 0.6607 | 1.0 | 9.53 | 7.443s | 0.0003 |
| X-CLIP | Fine-tuned (`xclip_msvd`) | 38.27% | 69.87% | 79.98% | 0.5241 | 2.0 | 14.13 | 22.533s | 0.0008 |

## Compare result files

After running the desired evaluators, compare result JSON files that exist against each other and Qwen3-VL:

```powershell
python .\MSVD_data\msvd_evaluate\compare.py
```

The script reports t2v and v2t metrics, skips missing result files, warns when candidate counts differ, and writes `results/comparison.json`.
