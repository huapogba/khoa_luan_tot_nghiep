"""Two-stage text->video retrieval on the dataset_build clips:

  stage 1 (fast)  : VLM + OCR/ASR bonus (same scoring as evaluate_queries.py) -> top-K clips per query
  stage 2a (slow) : Qwen3-VL-Reranker-2B cross-encoder scores (query text, video) for those K clips
  stage 2b (fast) : BAAI/bge-reranker-v2-m3 text reranker scores (query, ocr+asr text) - lightweight alternative

Speed-ups:
  - frame cache  : each clip decoded ONCE into JPEG frames, reused for video reranker
  - vision cache : video reranker's vision encoder output cached per clip (LRU)
  - text reranker: ~10x faster than video reranker; trades visual info for speed (uses OCR+ASR only)

Methods reported (overall + per query source visual / speech / ocr):
  - vlm only
  - vlm+ocr+asr (bonus)                       : stage 1 alone
  - rerank top-K video (...)                  : stage 2a (Qwen3-VL-Reranker), optionally with alphas
  - rerank top-K text (...)                   : stage 2b (bge-reranker-v2-m3), optionally with alphas
Clips outside top-K keep their stage-1 order below the reranked ones, so the reranker can only fix
queries whose ground truth is already in top-K ("GT in top-K" = the upper bound).

Both rerankers' scores are cached in evaluate/results/, so interrupted runs can resume.

Requirements: same as video_processing.py (sentence-transformers >= 6, transformers >= 4.57, qwen-vl-utils).
Run video_processing.py first.

Usage:
    python -m dataset_build.evaluate.evaluate_rankers --limit 20
    python -m dataset_build.evaluate.evaluate_rankers --reranker text --topk 20
    python -m dataset_build.evaluate.evaluate_rankers --reranker video --topk 10
"""

import argparse
import gc
import hashlib
import json
import random
import time
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from dataset_build.evaluate.evaluate_queries import (
    ASR_FILE, DOC_INSTRUCTION, OCR_FILE, QUERIES, QUERY_INSTRUCTION, TEXT_BATCH, VIDEO_EMB, VIDEO_META,
    BM25, gt_ranks, l2norm, load_json, load_queries, metrics, minmax_rows,
)
from dataset_build.paths import EVALUATION_RESULTS_DIR, ROOT

RERANKER_VIDEO = "Qwen/Qwen3-VL-Reranker-2B"
RERANKER_TEXT = "BAAI/bge-reranker-v2-m3"
RERANK_INSTRUCTION = "Retrieve videos relevant to the user's query."
FRAMES_DIR = EVALUATION_RESULTS_DIR / "rerank_frames"
OUT_JSON = EVALUATION_RESULTS_DIR / "eval_rerank_results.json"
SAVE_EVERY = 10   # queries between cache writes
TEMPORAL_PATCH = 2  # Qwen3-VL groups 2 frames per temporal patch -> keep an even frame count


# =========================
# Stage 1: VLM + OCR/ASR bonus (mirrors evaluate_queries.py)
# =========================
def stage1_scores(q_texts, ocr_docs, asr_docs, video_emb, args):
    from dataset_build.processing.video_processing import EMBED_DIM, load_model

    model = load_model()

    def encode(texts, prompt):
        emb = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
        nonempty = [i for i, t in enumerate(texts) if t]
        if nonempty:
            out = model.encode([texts[i] for i in nonempty], prompt=prompt, batch_size=TEXT_BATCH, show_progress_bar=True)
            emb[nonempty] = np.asarray(out, dtype=np.float32)
        return l2norm(emb)

    print("Encoding queries / OCR / ASR ...")
    q_emb = encode(q_texts, QUERY_INSTRUCTION)
    ocr_emb = encode(ocr_docs, DOC_INSTRUCTION)
    asr_emb = encode(asr_docs, DOC_INSTRUCTION)

    # free the embedding model before loading the reranker (6 GB GPU)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    s_vlm = q_emb @ video_emb.T
    bm25_ocr, bm25_asr = BM25(ocr_docs), BM25(asr_docs)
    s_ocr_bm25 = np.stack([bm25_ocr.scores(t) for t in q_texts])
    s_asr_bm25 = np.stack([bm25_asr.scores(t) for t in q_texts])
    s_ocr_dense, s_asr_dense = q_emb @ ocr_emb.T, q_emb @ asr_emb.T

    wd = args.w_dense

    def bonus(bm25, dense):
        best = bm25.max(axis=1, keepdims=True)
        best[best == 0] = 1.0
        rel = bm25 / best
        gate = (rel >= args.bonus_min) & (bm25 > 0)
        return np.where(gate, wd * np.clip(dense, 0, 1) + (1 - wd) * rel, 0.0)

    s_bonus = args.w_vlm * minmax_rows(s_vlm) + args.w_ocr * bonus(s_ocr_bm25, s_ocr_dense) \
        + args.w_asr * bonus(s_asr_bm25, s_asr_dense)
    return s_vlm, s_bonus


# =========================
# Frame cache: decode each clip once
# =========================
def extract_frames(video_path: Path, out_dir: Path, fps: float, max_frames: int, frame_size: int) -> None:
    """Sample ~fps frames/s (at most max_frames, even count) and store them as JPEGs + meta.json."""
    cap = cv2.VideoCapture(str(video_path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if src_fps <= 0 or total <= 0:
        cap.release()
        raise RuntimeError(f"không đọc được fps/số frame của {video_path.name}")
    n = int(min(max_frames, max(TEMPORAL_PATCH, round(total / src_fps * fps))))
    n -= n % TEMPORAL_PATCH
    wanted = np.linspace(0, total - 1, n).round().astype(int).tolist()

    frames, indices, i, want = [], [], 0, set(wanted)
    while len(frames) < n:
        ok, frame = cap.read()
        if not ok:
            break
        if i in want:
            h, w = frame.shape[:2]
            scale = frame_size / max(h, w)
            if scale < 1:
                frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            frames.append(frame)
            indices.append(i)
        i += 1
    cap.release()
    if len(frames) % TEMPORAL_PATCH:   # video ended early: keep an even count
        frames, indices = frames[:-1], indices[:-1]
    if not frames:
        raise RuntimeError(f"không lấy được frame nào từ {video_path.name}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for k, frame in enumerate(frames):
        cv2.imwrite(str(out_dir / f"{k:03d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    meta = {"fps": src_fps, "total_num_frames": total, "duration": total / src_fps, "frames_indices": indices}
    (out_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def load_frames(frame_dir: Path) -> dict:
    """Reranker video input: frame array [T, H, W, 3] (RGB uint8) + metadata (for Qwen3-VL timestamps)."""
    meta = load_json(frame_dir / "meta.json")
    files = sorted(frame_dir.glob("*.jpg"))
    frames = np.stack([cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB) for f in files])
    return {"array": frames, "video_metadata": meta}


# =========================
# Vision cache: reuse the reranker's vision-encoder output per clip
# =========================
class VisionCache:
    """Wraps Qwen3VLModel.get_video_features. Each video in a batch is identified by a hash of its processed
    pixels (identical frames -> identical pixels), so a clip's vision tokens + deepstack features are computed
    once and reused for every later query. Stored on CPU, LRU-bounded."""

    def __init__(self, vl_model, max_videos: int):
        self.vl = vl_model
        self.orig = vl_model.get_video_features
        self.merge = vl_model.visual.spatial_merge_size ** 2
        self.max_videos = max_videos
        self.store: OrderedDict[str, tuple] = OrderedDict()
        self.hits = self.misses = 0
        vl_model.get_video_features = self.get_video_features   # instance attribute shadows the method

    @staticmethod
    def _key(chunk: torch.Tensor, grid: torch.Tensor) -> str:
        h = hashlib.blake2b(digest_size=16)
        h.update(str(grid.tolist()).encode())
        h.update(chunk.detach().to(torch.float16).cpu().numpy().tobytes())
        return h.hexdigest()

    def get_video_features(self, pixel_values_videos, video_grid_thw=None, **kwargs):
        from transformers.models.qwen3_vl.modeling_qwen3_vl import BaseModelOutputWithDeepstackFeatures

        kwargs.pop("return_dict", None)
        rows = video_grid_thw.prod(-1).tolist()                      # patches per video
        chunks = torch.split(pixel_values_videos, rows)
        keys = [self._key(c, g) for c, g in zip(chunks, video_grid_thw)]

        miss = [i for i, k in enumerate(keys) if k not in self.store]
        self.hits += len(keys) - len(miss)
        self.misses += len(miss)
        if miss:
            out = self.orig(torch.cat([chunks[i] for i in miss]), video_grid_thw[miss], return_dict=True, **kwargs)
            tokens = [rows[i] // self.merge for i in miss]
            deep = [torch.split(layer, tokens) for layer in out.deepstack_features]
            for j, i in enumerate(miss):
                self.store[keys[i]] = (out.pooler_output[j].cpu(), [d[j].cpu() for d in deep])
        for k in keys:
            self.store.move_to_end(k)
        while len(self.store) > max(self.max_videos, len(keys)):
            self.store.popitem(last=False)

        dev = pixel_values_videos.device
        pooled = tuple(self.store[k][0].to(dev) for k in keys)
        n_layers = len(self.store[keys[0]][1])
        deepstack = [torch.cat([self.store[k][1][layer].to(dev) for k in keys]) for layer in range(n_layers)]
        return BaseModelOutputWithDeepstackFeatures(pooler_output=pooled, deepstack_features=deepstack)


def find_vl_model(root: torch.nn.Module):
    """Innermost module that owns the vision tower and get_video_features (Qwen3VLModel)."""
    found = [m for m in root.modules() if hasattr(m, "get_video_features") and hasattr(m, "visual")
             and isinstance(getattr(m, "visual", None), torch.nn.Module)]
    return found[-1] if found else None


# =========================
# Stage 2: Qwen3-VL-Reranker
# =========================
def load_reranker_video(args):
    from sentence_transformers import CrossEncoder

    kwargs = {"torch_dtype": torch.bfloat16} if torch.cuda.is_available() else {}
    model = CrossEncoder(RERANKER_VIDEO, model_kwargs=kwargs)

    # visual token budget (frames are pre-sampled, so only the resize budget matters here)
    vp = getattr(getattr(model[0], "processor", None), "video_processor", None)
    if vp is not None:
        vp.size = {"shortest_edge": vp.size["shortest_edge"], "longest_edge": args.max_video_tokens * 2048}
        vp.cap_pixels_per_frame = False
    else:
        print("[WARN] không tìm thấy video_processor của reranker, dùng cấu hình mặc định")

    vcache = None
    if not args.no_vision_cache:
        vl = find_vl_model(model)
        if vl is None:
            print("[WARN] không tìm thấy Qwen3VLModel bên trong reranker -> tắt vision cache")
        else:
            vcache = VisionCache(vl, args.vision_cache_size)
            print(f"Vision cache: bật ({type(vl).__name__}, tối đa {args.vision_cache_size} video trong RAM)")
    return model, vcache


def load_reranker_text(args):
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(RERANKER_TEXT)
    return model


class RerankFailures:
    """Counts consecutive failed pairs; aborts early so a systematic bug does not burn hours of GPU time."""
    LIMIT = 8

    def __init__(self):
        self.streak = 0

    def record(self, ok: bool, exc: Exception | None = None) -> None:
        self.streak = 0 if ok else self.streak + 1
        if self.streak >= self.LIMIT:
            raise RuntimeError(f"{self.LIMIT} cặp liên tiếp bị lỗi, dừng lại. Lỗi cuối: {type(exc).__name__}: {exc}")


def build_text_doc(ocr: str, asr: str) -> str:
    """Combine OCR and ASR into a single text document for text reranker."""
    parts = []
    if ocr.strip():
        parts.append(f"OCR: {ocr.strip()}")
    if asr.strip():
        parts.append(f"ASR: {asr.strip()}")
    return " ".join(parts) if parts else "(empty)"


def rerank_pairs_video(model, query, videos, failures: RerankFailures):
    """Raw video reranker logits for (query, video) pairs. A pair that fails gets NaN."""
    out = []
    for v in videos:
        try:
            s = model.predict(
                [(query, {"video": v["array"]})], prompt=RERANK_INSTRUCTION, batch_size=1, show_progress_bar=False,
                processing_kwargs={"video": {"do_sample_frames": False, "video_metadata": [v["video_metadata"]]}},
            )
            out.append(float(np.asarray(s).reshape(-1)[0]))
            failures.record(True)
        except Exception as exc:
            if isinstance(exc, torch.OutOfMemoryError):
                torch.cuda.empty_cache()
            tqdm.write(f"[SKIP] {type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}")
            out.append(np.nan)
            failures.record(False, exc)
    return np.array(out, dtype=np.float32)


def rerank_pairs_text(model, query, texts, failures: RerankFailures):
    """Raw text reranker scores for (query, text) pairs. A pair that fails gets NaN."""
    pairs = [(query, text) for text in texts]
    try:
        scores = model.predict(pairs, batch_size=32, show_progress_bar=False)
        for _ in range(len(pairs)):
            failures.record(True)
        return np.asarray(scores, dtype=np.float32)
    except Exception as exc:
        tqdm.write(f"[SKIP] {type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}")
        failures.record(False, exc)
        return np.full(len(pairs), np.nan, dtype=np.float32)


def load_cache(path: Path) -> dict:
    return load_json(path) if path.is_file() else {}


def save_cache(path: Path, cache: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)
    tmp.replace(path)


def cache_key(query: str, clip_id: str) -> str:
    return f"{clip_id}\t{query}"


# =========================
# Main
# =========================
def main() -> None:
    p = argparse.ArgumentParser(description="Stage-1 (VLM+OCR/ASR bonus) + reranker evaluation (video or text)")
    p.add_argument("--queries", type=Path, default=QUERIES)
    p.add_argument("--reranker", choices=["video", "text"], default="video", help="reranker type to use")
    p.add_argument("--topk", type=int, default=20, help="number of stage-1 candidates the reranker scores")
    p.add_argument("--alphas", type=str, default="0.3,0.5,0.6,0.7,0.8,0.9,1.0", help="fusion weights of the reranker score")
    p.add_argument("--limit", type=int, default=None, help="evaluate a random subset of N queries (testing)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fps", type=float, default=1.0, help="(video reranker only)")
    p.add_argument("--max-frames", type=int, default=16, help="(video reranker only)")
    p.add_argument("--frame-size", type=int, default=640, help="longest side of cached JPEG frames (video only)")
    p.add_argument("--max-video-tokens", type=int, default=512, help="(video reranker only)")
    p.add_argument("--vision-cache-size", type=int, default=64, help="clips whose vision features stay in RAM (video only)")
    p.add_argument("--no-vision-cache", action="store_true", help="(video reranker only)")
    # stage-1 settings (same defaults as evaluate_queries.py)
    p.add_argument("--w-vlm", type=float, default=1.0)
    p.add_argument("--w-ocr", type=float, default=0.3)
    p.add_argument("--w-asr", type=float, default=0.3)
    p.add_argument("--w-dense", type=float, default=0.5)
    p.add_argument("--bonus-min", type=float, default=0.3)
    p.add_argument("--cache", type=Path, default=None,
                   help="reranker score cache (default depends on reranker type and settings)")
    p.add_argument("--out", type=Path, default=OUT_JSON)
    args = p.parse_args()
    alphas = [float(a) for a in args.alphas.split(",") if a.strip()]

    # Cache path depends on reranker type
    if args.reranker == "video":
        tag = f"video_f{args.max_frames}_fps{args.fps:g}_s{args.frame_size}_t{args.max_video_tokens}"
        frames_root = FRAMES_DIR / f"f{args.max_frames}_fps{args.fps:g}_s{args.frame_size}"
    else:
        tag = "text"
        frames_root = None

    score_cache_path = args.cache or EVALUATION_RESULTS_DIR / f"rerank_cache_{tag}.json"

    # ---- corpus
    video_emb = l2norm(np.load(VIDEO_EMB).astype(np.float32))
    meta = load_json(VIDEO_META)
    clip_ids = [m["video_id"] for m in meta]
    clip_paths = [(ROOT / m["path"]).resolve() for m in meta]
    assert len(clip_ids) == len(video_emb), "metadata và embeddings không khớp số dòng"
    id2idx = {c: i for i, c in enumerate(clip_ids)}

    ocr_data, asr_data = load_json(OCR_FILE), load_json(ASR_FILE)
    ocr_docs = [(ocr_data.get(c, {}).get("ocr") or "").strip() for c in clip_ids]
    asr_docs = [(asr_data.get(c, {}).get("asr") or "").strip() for c in clip_ids]

    queries = load_queries(args.queries, set(id2idx))
    if args.limit and args.limit < len(queries):
        queries = random.Random(args.seed).sample(queries, args.limit)
    q_texts = [q["text"] for q in queries]
    gt_idx = np.array([id2idx[q["gt"]] for q in queries])
    print(f"Corpus: {len(clip_ids)} clips | Queries: {len(queries)} {dict(Counter(q['source'] for q in queries))}")

    # ---- stage 1
    s_vlm, s_stage1 = stage1_scores(q_texts, ocr_docs, asr_docs, video_emb, args)
    K = min(args.topk, len(clip_ids))
    top = np.argsort(-s_stage1, axis=1, kind="stable")[:, :K]          # [Q, K]
    in_topk = (top == gt_idx[:, None]).any(axis=1)
    print(f"Stage 1: GT nằm trong top-{K} ở {in_topk.mean():.2%} query (trần của reranker)")

    # ---- stage 2 (cached)
    cache = load_cache(score_cache_path)
    todo = [qi for qi in range(len(queries))
            if any(cache_key(q_texts[qi], clip_ids[d]) not in cache for d in top[qi])]
    # queries of the same clip have similar top-K -> process them together for vision-cache hits (video reranker)
    todo.sort(key=lambda qi: queries[qi]["gt"] if args.reranker == "video" else 0)
    print(f"Reranker ({args.reranker}): {len(queries) - len(todo)} query đã có trong cache, còn {len(todo)} query x {K} "
          f"(cache: {score_cache_path.name})")

    if todo:
        if args.reranker == "video":
            # ---- Video reranker: frame cache + vision encoder
            # frame cache: decode every needed clip once
            needed = sorted({int(d) for qi in todo for d in top[qi]})
            bad = set()
            for d in tqdm(needed, desc="Frame cache"):
                fdir = frames_root / clip_ids[d]
                if (fdir / "meta.json").is_file():
                    continue
                try:
                    extract_frames(clip_paths[d], fdir, args.fps, args.max_frames, args.frame_size)
                except Exception as exc:
                    bad.add(d)
                    tqdm.write(f"[SKIP] {clip_ids[d]}: {exc}")

            reranker, vcache = load_reranker_video(args)
            failures = RerankFailures()
            t0, n_pairs = time.time(), 0
            try:
                for n, qi in enumerate(tqdm(todo, desc="Reranking (video)")):
                    missing = [d for d in top[qi] if cache_key(q_texts[qi], clip_ids[d]) not in cache]
                    ok = [d for d in missing if d not in bad]
                    for d in missing:
                        if d in bad:
                            cache[cache_key(q_texts[qi], clip_ids[d])] = None
                    if ok:
                        videos = [load_frames(frames_root / clip_ids[d]) for d in ok]
                        scores = rerank_pairs_video(reranker, q_texts[qi], videos, failures)
                        for d, s in zip(ok, scores):
                            cache[cache_key(q_texts[qi], clip_ids[d])] = None if np.isnan(s) else float(s)
                        n_pairs += len(ok)
                    if (n + 1) % SAVE_EVERY == 0:
                        save_cache(score_cache_path, cache)
            except (KeyboardInterrupt, RuntimeError) as exc:
                cache = {k: v for k, v in cache.items() if v is not None}
                save_cache(score_cache_path, cache)
                print(f"\n[STOP] {exc if isinstance(exc, RuntimeError) else 'dừng giữa chừng'}; cache: {score_cache_path.name}")
                return
            save_cache(score_cache_path, cache)
            dt = time.time() - t0
            print(f"Video reranker: {n_pairs} cặp trong {dt:.0f}s ({dt / max(n_pairs, 1):.2f}s/cặp)")
            if vcache is not None:
                total = vcache.hits + vcache.misses
                print(f"Vision cache: {vcache.hits}/{total} video dùng lại ({vcache.hits / max(total, 1):.1%})")
        else:
            # ---- Text reranker: no frame cache needed, just OCR + ASR
            text_docs = [build_text_doc(ocr_docs[d], asr_docs[d]) for d in range(len(clip_ids))]
            reranker = load_reranker_text(args)
            failures = RerankFailures()
            t0, n_pairs = time.time(), 0
            try:
                for n, qi in enumerate(tqdm(todo, desc="Reranking (text)")):
                    missing = [d for d in top[qi] if cache_key(q_texts[qi], clip_ids[d]) not in cache]
                    if missing:
                        texts = [text_docs[d] for d in missing]
                        scores = rerank_pairs_text(reranker, q_texts[qi], texts, failures)
                        for d, s in zip(missing, scores):
                            cache[cache_key(q_texts[qi], clip_ids[d])] = None if np.isnan(s) else float(s)
                        n_pairs += len(missing)
                    if (n + 1) % SAVE_EVERY == 0:
                        save_cache(score_cache_path, cache)
            except (KeyboardInterrupt, RuntimeError) as exc:
                cache = {k: v for k, v in cache.items() if v is not None}
                save_cache(score_cache_path, cache)
                print(f"\n[STOP] {exc if isinstance(exc, RuntimeError) else 'dừng giữa chừng'}; cache: {score_cache_path.name}")
                return
            save_cache(score_cache_path, cache)
            dt = time.time() - t0
            print(f"Text reranker: {n_pairs} cặp trong {dt:.0f}s ({dt / max(n_pairs, 1):.2f}s/cặp)")

    ce = np.array([[cache.get(cache_key(q_texts[qi], clip_ids[d])) for d in top[qi]]
                   for qi in range(len(queries))], dtype=np.float64).astype(np.float32)  # None -> nan
    n_fail = int(np.isnan(ce).sum())
    if n_fail:
        print(f"[WARN] {n_fail} cặp (query, video) reranker lỗi -> dùng điểm thấp nhất của query đó")
        row_min = np.nanmin(np.where(np.isnan(ce).all(axis=1, keepdims=True), 0.0, ce), axis=1, keepdims=True)
        ce = np.where(np.isnan(ce), row_min, ce)

    # ---- fuse inside top-K; everything outside top-K stays below (stage-1 order)
    rows = np.arange(len(queries))[:, None]
    ce_n = minmax_rows(ce)
    s1_n = minmax_rows(s_stage1[rows, top])
    offset = s_stage1.max() + 10.0   # guarantees top-K > rest

    def place(topk_scores):
        s = s_stage1.copy()
        s[rows, top] = offset + topk_scores
        return s

    reranker_name = "video" if args.reranker == "video" else "text"
    methods = {
        "vlm only": s_vlm,
        "vlm+ocr+asr (bonus)": s_stage1,
        f"rerank top-{K} ({reranker_name} only)": place(ce_n + 1e-6 * s1_n),   # stage-1 only breaks ties
    }
    for a in alphas:
        methods[f"rerank top-{K} ({reranker_name} alpha={a:g})"] = place(a * ce_n + (1 - a) * s1_n)

    # ---- metrics
    sources = sorted({q["source"] for q in queries})
    src_arr = np.array([q["source"] for q in queries])
    results, per_query = defaultdict(dict), {}
    for name, s in methods.items():
        r = gt_ranks(s, gt_idx)
        per_query[name] = r.tolist()
        results[name]["all"] = metrics(r)
        for src in sources:
            results[name][src] = metrics(r[src_arr == src])

    cols = ["R@1", "R@5", "R@10", "MRR", "MedR"]
    width = max(len(n) for n in methods) + 2
    for split in ["all"] + sources:
        mask = np.ones(len(queries), bool) if split == "all" else src_arr == split
        print(f"\n=== {split} (n={int(mask.sum())}, GT in top-{K}: {in_topk[mask].mean():.1%}) ===")
        print(f"{'method':<{width}}" + "".join(f"{c:>8}" for c in cols))
        for name in methods:
            m = results[name][split]
            print(f"{name:<{width}}" + "".join(f"{m[c]:>8.2f}" if c != "MedR" else f"{m[c]:>8.1f}" for c in cols))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    reranker_config = {
        "type": args.reranker,
        "model": RERANKER_VIDEO if args.reranker == "video" else RERANKER_TEXT,
        "instruction": RERANK_INSTRUCTION,
    }
    if args.reranker == "video":
        reranker_config.update({
            "fps": args.fps, "max_frames": args.max_frames, "frame_size": args.frame_size,
            "max_video_tokens": args.max_video_tokens, "vision_cache": not args.no_vision_cache,
        })

    with args.out.open("w", encoding="utf-8") as f:
        json.dump({
            "config": {
                "reranker": reranker_config,
                "topk": K, "alphas": alphas,
                "stage1": {"w_vlm": args.w_vlm, "w_ocr": args.w_ocr, "w_asr": args.w_asr,
                           "w_dense": args.w_dense, "bonus_min": args.bonus_min},
                "n_queries": len(queries), "n_clips": len(clip_ids),
                "gt_in_topk": float(in_topk.mean() * 100)
            },
            "results": results,
            "per_query": [{**q, **{f"rank[{name}]": per_query[name][i] for name in methods}}
                          for i, q in enumerate(queries)],
        }, f, ensure_ascii=False, indent=2)
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
