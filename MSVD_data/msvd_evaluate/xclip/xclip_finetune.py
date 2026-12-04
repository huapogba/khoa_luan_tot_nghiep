"""
Fine-tune X-CLIP on the MSVD train split.

Starts from microsoft/xclip-base-patch32 (Kinetics-400). 8 frames per video.
Uses XCLIPModel's own forward: MIT video embedding, video-conditioned text
prompts, symmetric contrastive loss over the batch (return_loss=True).

Two learning rates (as in the X-CLIP paper, new modules x10):
    --lr      CLIP backbone (image + text towers)
    --new-lr  X-CLIP-specific modules: cross-frame message tokens, MIT,
              prompt generator, visual prompt projection

Single 6 GB GPU: batch 32, bf16 autocast + gradient checkpointing, one
random caption per video per epoch. The best epoch on the val split is kept.

Data  : MSVD_data/msvd_train.json, MSVD_data/msvd_val.json,
        MSVD_data/Video/train, MSVD_data/Video/val
Output: MSVD_data/msvd_evaluate/checkpoints/xclip_msvd/
        (HF XCLIPModel + processor + training_log.json)

Then evaluate on the test split:
    python MSVD_data/msvd_evaluate/xclip/xclip_processing.py --checkpoint MSVD_data/msvd_evaluate/checkpoints/xclip_msvd
    python MSVD_data/msvd_evaluate/xclip/xclip_evaluate.py   --checkpoint MSVD_data/msvd_evaluate/checkpoints/xclip_msvd

Example:
    python MSVD_data/msvd_evaluate/xclip/xclip_finetune.py
    python MSVD_data/msvd_evaluate/xclip/xclip_finetune.py --batch-size 16
    python MSVD_data/msvd_evaluate/xclip/xclip_finetune.py --limit 64 --epochs 1   # smoke test
"""

import argparse
import sys
from pathlib import Path

import torch

EVAL_DIR = Path(__file__).resolve().parents[1]
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from finetune_common import CHECKPOINT_DIR, add_common_args, train
from msvd_common import DEVICE, setup_stdout
from xclip_evaluate import encode_texts, similarity
from xclip_processing import NUM_FRAMES, video_features_from_pixels

BASE_MODEL = "microsoft/xclip-base-patch32"
MAX_WORDS = 32


class XClipAdapter:
    name = f"X-CLIP from {BASE_MODEL}"
    tag = "xclip"
    num_frames = NUM_FRAMES
    new_prefixes = ("mit.", "prompts_", "message_")

    def __init__(self, base_model):
        from transformers import AutoProcessor, XCLIPModel

        self.processor = AutoProcessor.from_pretrained(base_model)
        self.model = XCLIPModel.from_pretrained(base_model).to(DEVICE)
        image_processor = self.processor.image_processor
        self.mean, self.std = image_processor.image_mean, image_processor.image_std

    def to_uint8(self, frames):
        x = self.processor.image_processor(
            images=frames, do_rescale=False, do_normalize=False, return_tensors="pt"
        )["pixel_values"]
        return x.reshape(-1, *x.shape[-3:]).round().clamp(0, 255).to(torch.uint8)

    def tokenize(self, texts):
        return self.processor.tokenizer(
            texts, padding=True, truncation=True, max_length=MAX_WORDS, return_tensors="pt"
        ).to(DEVICE)

    def loss(self, pixels, tokens):
        out = self.model(pixel_values=pixels, return_loss=True, **tokens)
        return out.loss.float()

    def similarity(self, pixel_batches, captions):
        videos, patches = [], []
        for p in pixel_batches:
            v, pt = video_features_from_pixels(self.model, p)
            videos.append(v.float())
            patches.append(pt.float())

        text = encode_texts(self.processor, self.model, captions, 256)
        return similarity(
            self.model, text,
            torch.cat(videos).cpu().numpy(), torch.cat(patches).cpu().numpy(),
            text_chunk=4096,
        )

    def save(self, path):
        self.model.save_pretrained(path)
        self.processor.save_pretrained(path)


def main():
    setup_stdout()

    parser = argparse.ArgumentParser(description="Fine-tune X-CLIP on MSVD train.")
    parser.add_argument("--base-model", default=BASE_MODEL)
    add_common_args(
        parser, CHECKPOINT_DIR / "xclip_msvd",
        lr=1e-6, new_lr=1e-5, batch_size=32, epochs=20,
    )
    args = parser.parse_args()

    train(XClipAdapter(args.base_model), args)


if __name__ == "__main__":
    main()
