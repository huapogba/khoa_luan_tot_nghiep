"""
X-CLIP: text-to-video retrieval on MSVD test.

Needs msvd_evaluate/features/xclip_video.npz (run xclip_processing.py first).

Score, as in XCLIPModel.forward: for every (caption, video) pair the caption
embedding is shifted by the prompt generator, which attends to that video's
patch features:
    t' = t + PromptGenerator(t, patches_v)
    score = cos(t', video_v)
so the text side is recomputed per video (27k captions x 663 videos, on GPU).

Output: msvd_evaluate/results/xclip_results.json

Example:
    python MSVD_data/msvd_evaluate/xclip/xclip_evaluate.py
    python MSVD_data/msvd_evaluate/xclip/xclip_evaluate.py --all-videos
    python MSVD_data/msvd_evaluate/xclip/xclip_evaluate.py --checkpoint MSVD_data/msvd_evaluate/checkpoints/xclip_msvd
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

EVAL_DIR = Path(__file__).resolve().parents[1]
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from msvd_common import (
    DEVICE, DTYPE, FEATURE_DIR, JSON_FILE, RESULT_DIR, flatten_captions, load_features,
    load_records, normalize, pooled, score_and_report, select_candidates, setup_stdout,
)

MODEL_NAME = "microsoft/xclip-base-patch32"
FEATURE_FILE = FEATURE_DIR / "xclip_video.npz"
OUTPUT_FILE = RESULT_DIR / "xclip_results.json"
FT_FEATURE_FILE = FEATURE_DIR / "xclip_ft_video.npz"   # with --checkpoint
FT_OUTPUT_FILE = RESULT_DIR / "xclip_ft_results.json"


@torch.no_grad()
def encode_texts(processor, model, texts, batch_size):
    """
    Projected caption embeddings BEFORE the video prompt (not normalised).
    """
    out = []

    for i in tqdm(range(0, len(texts), batch_size), desc="Caption"):
        tok = processor.tokenizer(
            texts[i:i + batch_size], padding=True, truncation=True,
            max_length=77, return_tensors="pt",
        ).to(DEVICE)
        out.append(pooled(model.get_text_features(**tok)))

    return torch.cat(out)


@torch.no_grad()
def similarity(model, text, videos, patches, text_chunk):
    """
    captions x videos cosine matrix with video-conditioned text.
    """
    sim = np.empty((len(text), len(videos)), dtype=np.float32)

    for v in tqdm(range(len(videos)), desc="X-CLIP scoring"):
        video = normalize(torch.from_numpy(videos[v]).to(DEVICE).float())
        visual = torch.from_numpy(patches[v]).to(DEVICE, text.dtype)[None]

        for s in range(0, len(text), text_chunk):
            t = text[s:s + text_chunk][None]
            t = normalize((t + model.prompts_generator(t, visual))[0].float())
            # fp32 even under autocast: bf16 scores tie and inflate ranks
            with torch.autocast(DEVICE, enabled=False):
                sim[s:s + text_chunk, v] = (t @ video).cpu().numpy()

    return sim


def main():
    setup_stdout()

    parser = argparse.ArgumentParser(description="Evaluate X-CLIP on MSVD.")
    parser.add_argument("--json", type=Path, default=JSON_FILE)
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Fine-tuned model folder (xclip_finetune.py) instead of the base model.")
    parser.add_argument("--features", type=Path, default=None)
    parser.add_argument("--all-videos", action="store_true",
                        help="Do not restrict candidates to the Qwen index's videos.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--text-chunk", type=int, default=4096,
                        help="Captions per prompt-generator call. Lower it on OOM.")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    model_name = str(args.checkpoint.resolve()) if args.checkpoint else MODEL_NAME
    features = args.features or (FT_FEATURE_FILE if args.checkpoint else FEATURE_FILE)
    output = args.output or (FT_OUTPUT_FILE if args.checkpoint else OUTPUT_FILE)

    feats = load_features(features)
    if str(feats["model"]) != model_name:
        raise ValueError(f"{features} was made with {feats['model']}, not {model_name}.")

    records, rows = select_candidates(load_records(args.json), feats["video_ids"], args.all_videos)
    captions, owner = flatten_captions(records)
    print(f"Candidates: {len(records)} videos   Queries: {len(captions)} captions")

    from transformers import AutoProcessor, XCLIPModel

    processor = AutoProcessor.from_pretrained(model_name)
    model = XCLIPModel.from_pretrained(model_name, dtype=DTYPE).to(DEVICE).eval()

    text = encode_texts(processor, model, captions, args.batch_size)
    sim = similarity(
        model, text, feats["video"][rows], feats["patches"][rows], args.text_chunk
    )

    score_and_report(
        sim, records, owner,
        {"model": model_name, "frames": int(feats["frames"]),
         "score": "cos(text + PromptGenerator(text, video patches), MIT video embedding)"},
        output,
    )


if __name__ == "__main__":
    main()
