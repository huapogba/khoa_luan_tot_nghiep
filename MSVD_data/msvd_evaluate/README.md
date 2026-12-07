# MSVD retrieval baselines

Run commands from the repository root. The scripts resolve the MSVD dataset
and shared modules from their own file locations, so they do not depend on
the current working directory for imports or default input/output folders.

## Layout

- `clip/`: zero-shot CLIP processing and evaluation.
- `clip4clip/`: CLIP4Clip processing, evaluation, and fine-tuning.
- `languagebind/`: LanguageBind processing, evaluation, fine-tuning, and model implementation.
- `xclip/`: X-CLIP processing, evaluation, and fine-tuning.
- Shared support stays in this folder: `msvd_common.py`, `finetune_common.py`,
  `clip_encoder.py`, and `compare.py`.

The scripts use `MSVD_data/msvd_test.json` and `MSVD_data/Video/test` by
default. Fine-tuning additionally uses the `train` and `val` splits.

## Run a baseline

Each model's processing step creates video features; run its evaluation step
afterward:

```powershell
# CLIP
python .\MSVD_data\msvd_evaluate\clip\clip_processing.py
python .\MSVD_data\msvd_evaluate\clip\clip_evaluate.py

# CLIP4Clip
python .\MSVD_data\msvd_evaluate\clip4clip\clip4clip_processing.py
python .\MSVD_data\msvd_evaluate\clip4clip\clip4clip_evaluate.py

# LanguageBind
python .\MSVD_data\msvd_evaluate\languagebind\languagebind_processing.py
python .\MSVD_data\msvd_evaluate\languagebind\languagebind_evaluate.py

# X-CLIP
python .\MSVD_data\msvd_evaluate\xclip\xclip_processing.py
python .\MSVD_data\msvd_evaluate\xclip\xclip_evaluate.py
```

By default, features, metrics, frame caches, and fine-tuned checkpoints remain
in the shared `features/`, `results/`, `cache/`, and `checkpoints/` folders in
this directory. Existing artifacts are not moved by the script reorganization.

To fine-tune a model, run its `*_finetune.py` script first, then pass the
resulting checkpoint directory to both processing and evaluation with
`--checkpoint`. For example:

```powershell
python .\MSVD_data\msvd_evaluate\clip4clip\clip4clip_finetune.py
python .\MSVD_data\msvd_evaluate\clip4clip\clip4clip_processing.py --checkpoint .\MSVD_data\msvd_evaluate\checkpoints\clip4clip_msvd
python .\MSVD_data\msvd_evaluate\clip4clip\clip4clip_evaluate.py --checkpoint .\MSVD_data\msvd_evaluate\checkpoints\clip4clip_msvd
```

Compare result files that exist with:

```powershell
python .\MSVD_data\msvd_evaluate\compare.py
```
