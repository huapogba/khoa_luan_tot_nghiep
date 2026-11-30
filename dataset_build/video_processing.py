"""Embed the clips in dataset_build/clips with Qwen3-VL-Embedding-2B (768-dim, MRL-truncated)
and build a FAISS IndexFlatIP (cosine, vectors are L2-normalized).

Requirements:
    pip install sentence-transformers "transformers>=4.57.0" qwen-vl-utils accelerate opencv-python faiss-cpu

Outputs (row i of every file = the same clip):
  - OUT_DIR/index_qwen3vl_768.faiss  : FAISS IndexFlatIP
  - OUT_DIR/embeddings_768.npy       : float32 [N, 768], L2-normalized
  - OUT_DIR/metadata_qwen3vl.json    : clip metadata (merged from clips.json when available)

Usage:
    python video_processing.py
    python video_processing.py --clips-dir clips --out-dir bin --limit 5   # quick test
"""

import argparse
import json
from pathlib import Path

import cv2
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# =========================
# CONFIGURATION
# =========================
ROOT = Path(__file__).resolve().parent
CLIPS_DIR = ROOT / "clips"
CLIPS_META = ROOT / "clips.json"
OUT_DIR = ROOT / "bin"

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

MODEL_NAME = "Qwen/Qwen3-VL-Embedding-2B"
EMBED_DIM = 768                     # MRL truncation (model supports 64..2048)
INSTRUCTION = "Represent the video for retrieval."  # English instruction is recommended even for Vietnamese content

# Visual token budget (clips are ~20s). Each visual token ~ 16x16 px * 2 frames * 2x2 merge = 2048 px.
VIDEO_FPS = 1
VIDEO_MAX_FRAMES = 32
VIDEO_MAX_TOKENS = 1024             # raise if VRAM allows (better quality), lower if OOM

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def discover_videos(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Không tồn tại thư mục: {folder}")
    videos = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    if not videos:
        raise FileNotFoundError(f"Không tìm thấy video nào trong {folder}")
    return videos


def get_duration_seconds(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    return frames / fps if fps > 0 else 0.0


def load_model() -> SentenceTransformer:
    model_kwargs = {"torch_dtype": torch.bfloat16} if DEVICE == "cuda" else {}
    model = SentenceTransformer(MODEL_NAME, device=DEVICE, model_kwargs=model_kwargs, truncate_dim=EMBED_DIM)

    vp = model[0].processor.video_processor
    vp.fps = VIDEO_FPS
    vp.max_frames = VIDEO_MAX_FRAMES
    vp.size = {"shortest_edge": vp.size["shortest_edge"], "longest_edge": VIDEO_MAX_TOKENS * 2048}
    vp.cap_pixels_per_frame = False
    return model


def embed_videos(model: SentenceTransformer, videos: list[Path]) -> tuple[np.ndarray, list[Path]]:
    """Encode one video at a time; unreadable/OOM videos are skipped, not fatal."""
    embedded, kept, failed = [], [], []
    for video_path in tqdm(videos, desc="Encoding videos"):
        try:
            emb = model.encode(
                [{"video": str(video_path.resolve())}],
                prompt=INSTRUCTION,
                batch_size=1,
                show_progress_bar=False,
            )
        except Exception as exc:
            if isinstance(exc, torch.OutOfMemoryError):
                torch.cuda.empty_cache()
            failed.append((video_path, str(exc).splitlines()[0] if str(exc) else type(exc).__name__))
            tqdm.write(f"[SKIP] {video_path.name}: {failed[-1][1]}")
            continue
        embedded.append(np.asarray(emb, dtype="float32")[0])
        kept.append(video_path)

    if failed:
        print(f"\nBỏ qua {len(failed)} video không encode được:")
        for p, reason in failed:
            print(f"  - {p.name}: {reason}")
    if not embedded:
        raise RuntimeError("Không encode được video nào.")

    embs = np.stack(embedded)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return embs / norms, kept


def build_metadata(videos: list[Path], clips_meta_path: Path) -> list[dict]:
    by_id = {}
    if clips_meta_path.is_file():
        with clips_meta_path.open(encoding="utf-8") as f:
            by_id = {c["video_id"]: c for c in json.load(f)}
    out = []
    for p in videos:
        entry = dict(by_id.get(p.stem, {"video_id": p.stem, "video": p.name}))
        entry["path"] = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
        entry["duration"] = round(get_duration_seconds(p), 3)
        out.append(entry)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3-VL-Embedding-2B video embeddings (768-d) -> FAISS")
    parser.add_argument("--clips-dir", type=Path, default=CLIPS_DIR)
    parser.add_argument("--clips-meta", type=Path, default=CLIPS_META)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--limit", type=int, default=None, help="only embed the first N videos (testing)")
    args = parser.parse_args()

    videos = discover_videos(args.clips_dir)
    if args.limit:
        videos = videos[: args.limit]
    print(f"{len(videos)} videos | model={MODEL_NAME} | dim={EMBED_DIM} | device={DEVICE}")

    model = load_model()
    embeddings, videos = embed_videos(model, videos)
    metadata = build_metadata(videos, args.clips_meta)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    index_path = args.out_dir / f"index_qwen3vl_{EMBED_DIM}.faiss"
    emb_path = args.out_dir / f"embeddings_{EMBED_DIM}.npy"
    meta_path = args.out_dir / "metadata_qwen3vl.json"

    faiss.write_index(index, str(index_path))
    np.save(emb_path, embeddings)
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"Saved FAISS index ({index.ntotal} x {embeddings.shape[1]}) -> {index_path}")
    print(f"Saved embeddings -> {emb_path}")
    print(f"Saved {len(metadata)} metadata entries -> {meta_path}")


if __name__ == "__main__":
    main()
