"""
X-CLIP: embed the MSVD test videos.

Model: microsoft/xclip-base-patch32 (Ni et al. 2022, trained on Kinetics-400,
not on MSVD). 8 uniform frames -> CLIP image tower -> multi-frame
integration transformer (MIT) -> one 512-D video vector.

X-CLIP also conditions the TEXT on the video (prompt generator), so the
frame-averaged patch features are saved too; xclip_evaluate.py needs them.

Input : MSVD_data/msvd_test.json, MSVD_data/Video/test/*.avi
Output: msvd_evaluate/features/xclip_video.npz  (video_ids, video, patches)
        msvd_evaluate/features/xclip_ft_video.npz  with --checkpoint

Example:
    python MSVD_data/msvd_evaluate/xclip/xclip_processing.py
    python MSVD_data/msvd_evaluate/xclip/xclip_processing.py --checkpoint MSVD_data/msvd_evaluate/checkpoints/xclip_msvd
    python MSVD_data/msvd_evaluate/xclip/xclip_processing.py --limit 20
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
    DEVICE, DTYPE, FEATURE_DIR, JSON_FILE, VIDEO_DIR, load_records, read_frames,
    setup_stdout, video_path,
)

MODEL_NAME = "microsoft/xclip-base-patch32"
NUM_FRAMES = 8  # the checkpoint was trained with 8 frames
OUTPUT_FILE = FEATURE_DIR / "xclip_video.npz"
FT_OUTPUT_FILE = FEATURE_DIR / "xclip_ft_video.npz"  # with --checkpoint


def video_features_from_pixels(model, pixels):
    """
    pixels (B, T, 3, H, W), normalised. Same steps as XCLIPModel.forward:
    MIT video embedding (B, D) + the frame-averaged, projected patch
    features (B, P, D) fed to the prompt generator.
    """
    b, t, c, h, w = pixels.shape

    vis = model.vision_model(pixel_values=pixels.reshape(-1, c, h, w))
    cls = model.visual_projection(vis.pooler_output).view(b, t, -1)
    video = model.mit(cls).pooler_output

    patches = model.prompts_visual_layernorm(vis.last_hidden_state[:, 1:, :])
    patches = patches @ model.prompts_visual_projection
    patches = patches.view(b, t, -1, video.shape[-1]).mean(dim=1)

    return video, patches


@torch.no_grad()
def encode_video(processor, model, frames):
    pixels = processor(videos=[frames], return_tensors="pt")["pixel_values"]
    video, patches = video_features_from_pixels(model, pixels.to(DEVICE, DTYPE))
    return video[0].float().cpu().numpy(), patches[0].float().cpu().numpy()


def main():
    setup_stdout()

    parser = argparse.ArgumentParser(description="Embed MSVD test videos with X-CLIP.")
    parser.add_argument("--json", type=Path, default=JSON_FILE)
    parser.add_argument("--video-dir", type=Path, default=VIDEO_DIR)
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Fine-tuned model folder (xclip_finetune.py) instead of the base model.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    model_name = str(args.checkpoint.resolve()) if args.checkpoint else MODEL_NAME
    output = args.output or (FT_OUTPUT_FILE if args.checkpoint else OUTPUT_FILE)

    from transformers import AutoProcessor, XCLIPModel

    processor = AutoProcessor.from_pretrained(model_name)
    model = XCLIPModel.from_pretrained(model_name, dtype=DTYPE).to(DEVICE).eval()

    records = load_records(args.json)[:args.limit]
    video_ids, videos, patches, failed = [], [], [], []

    for r in tqdm(records, desc="X-CLIP video"):
        try:
            frames = read_frames(video_path(r["video_id"], args.video_dir), NUM_FRAMES)
        except RuntimeError as e:
            failed.append(r["video_id"])
            print(f"\n{e}")
            continue
        v, p = encode_video(processor, model, frames)
        video_ids.append(r["video_id"])
        videos.append(v)
        patches.append(p.astype(np.float16))

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        video_ids=np.array(video_ids),
        video=np.stack(videos).astype(np.float32),
        patches=np.stack(patches),
        model=np.array(model_name),
        frames=np.array(NUM_FRAMES),
    )

    print(f"\nEncoded {len(video_ids)} videos ({len(failed)} failed) -> {output}")


if __name__ == "__main__":
    main()
