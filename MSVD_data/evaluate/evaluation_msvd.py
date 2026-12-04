"""
MSVD evaluation: Qwen3-VL embeddings with optional OCR/audio text fusion.

Only loads files produced offline, no video is reprocessed:
    MSVD_data/msvd_test.json         -> 670 test videos, ~40 captions each (down_msvd.py)
    MSVD_data/processing/data/index_msvd.faiss   -> video vectors (768-D)
    MSVD_data/processing/data/metadata_msvd.json -> video_id of every FAISS row

Build the index first:
    python down_msvd.py
    python MSVD_data/processing/video_processing.py

Protocol (standard MSVD multi-caption, as in CLIP4Clip / X-CLIP):
    t2v: EVERY caption (27,763) is a query, ranked against the 670 test
         videos. Rank = number of videos whose score >= the correct one
         (ties count against it, so ranks are never optimistic).
    v2t: every video is a query against every caption; its rank is the
         rank of its best-scoring own caption among all captions.
    --first-caption: one query per video (its first caption), the same
         protocol as evaluation_textVR_full.py, for a direct comparison.

The VLM cosine score is the backbone. OCR and audio transcripts add a
confidence bonus for rare caption words that match a video's extracted text.
Caption embeddings are cached so a re-run only re-scores.

Metrics: R@1, R@5, R@10, MRR, MdR, Mean Rank.

Example:
    python evaluation_msvd.py
    python evaluation_msvd.py --first-caption
    python evaluation_msvd.py --limit 50 --batch-size 4
    python evaluation_msvd.py --no-audio
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MSVD_DIR = PROJECT_ROOT / "MSVD_data"
TEXTVR_EVALUATE_DIR = PROJECT_ROOT / "TextVR_data" / "evaluate"
sys.path.insert(0, str(TEXTVR_EVALUATE_DIR))

from evaluation_textVR_full import (
    BM25_B,
    BM25_K1,
    MODEL_NAME,
    VIDEO_INSTRUCTION,
    calculate_metrics,
    confidence_bonus,
    encode_texts,
    load_json,
    load_model,
    load_video_vectors,
    rare_caption_terms,
    tokenize,
    zscore_per_query,
)


# ---------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------
PROCESSING_DATA_DIR = MSVD_DIR / "processing" / "data"

JSON_FILE = MSVD_DIR / "msvd_test.json"
INDEX_FILE = PROCESSING_DATA_DIR / "index_msvd.faiss"
METADATA_FILE = PROCESSING_DATA_DIR / "metadata_msvd.json"
OCR_FILE = PROCESSING_DATA_DIR / "metadata_msvd_ocr.json"
AUDIO_FILE = PROCESSING_DATA_DIR / "metadata_msvd_audio.json"
CACHE_FILE = PROCESSING_DATA_DIR / "msvd_caption_emb.npz"

DEFAULT_BATCH_SIZE = 16
DEFAULT_OCR_BONUS_WEIGHT = 0.2
DEFAULT_AUDIO_BONUS_WEIGHT = 0.2
DEFAULT_OCR_MIN_SCORE = 1.0
DEFAULT_AUDIO_MIN_SCORE = 1.0
DEFAULT_RARE_RATIO = 0.01
TOP_K_SAVED = 5


# ---------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------
def load_records(json_file):
    """
    [{"video_id", "captions": [...]}], one per test video.
    """
    records = []

    for item in load_json(json_file):
        video_id = str(item.get("video_id") or Path(item.get("video", "")).stem)
        captions = [str(c).strip() for c in item.get("caption") or [] if str(c).strip()]

        if video_id and captions:
            records.append({"video_id": video_id, "captions": captions})

    return records


def encode_captions(captions, embed_dim, batch_size, cache_file):
    """
    Caption embeddings, reused from cache_file when it holds exactly the
    same captions with the same model and dimension.
    """
    key = f"{MODEL_NAME}|{embed_dim}|{VIDEO_INSTRUCTION}"

    if cache_file and cache_file.exists():
        cached = np.load(cache_file, allow_pickle=False)
        if str(cached["key"]) == key and list(cached["captions"]) == captions:
            print(f"Caption embeddings loaded from cache: {cache_file}")
            return cached["embeddings"]

    model = load_model(embed_dim)

    print("\nEncoding captions...")
    embeddings = encode_texts(
        model, captions, VIDEO_INSTRUCTION, batch_size, "Caption"
    )

    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_file,
            key=np.array(key),
            captions=np.array(captions),
            embeddings=embeddings,
        )

    return embeddings


def load_source_texts(path, video_ids, field):
    """Return one deduplicated OCR/transcript text per video ID."""
    by_id = {
        str(item.get("video_id")): item
        for item in load_json(path)
        if item.get("video_id") is not None
    }
    missing = [video_id for video_id in video_ids if video_id not in by_id]
    texts = []

    for video_id in video_ids:
        raw = str(by_id.get(video_id, {}).get(field, "") or "")
        lines = dict.fromkeys(line.strip() for line in raw.splitlines() if line.strip())
        texts.append(" ".join(lines))

    return texts, missing


def bm25_scores(queries, texts, rare_terms, label):
    """Score captions against source text without a dense query-vocabulary matrix."""
    doc_tokens = [tokenize(text) for text in texts]
    usable_docs = [i for i, tokens in enumerate(doc_tokens) if tokens]
    print(f"  {label}: {len(usable_docs)}/{len(texts)} videos have usable words")

    scores = np.zeros((len(queries), len(texts)), dtype=np.float32)
    rare_match = np.zeros((len(queries), len(texts)), dtype=bool)

    if not usable_docs:
        scores.fill(np.nan)
        return scores, rare_match

    term_frequencies = {}
    document_frequency = {}
    doc_lengths = np.zeros(len(texts), dtype=np.float32)

    for doc_id in usable_docs:
        counts = {}
        for token in doc_tokens[doc_id]:
            counts[token] = counts.get(token, 0) + 1
        doc_lengths[doc_id] = len(doc_tokens[doc_id])
        for token, count in counts.items():
            term_frequencies.setdefault(token, {})[doc_id] = count
            document_frequency[token] = document_frequency.get(token, 0) + 1

    average_length = float(doc_lengths[usable_docs].mean())
    term_weights = {}
    term_documents = {}
    n_docs = len(usable_docs)

    for token, frequencies in term_frequencies.items():
        df = document_frequency[token]
        idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
        weights = np.zeros(len(texts), dtype=np.float32)
        present = np.zeros(len(texts), dtype=bool)
        for doc_id, frequency in frequencies.items():
            norm = BM25_K1 * (
                1.0 - BM25_B + BM25_B * doc_lengths[doc_id] / average_length
            )
            weights[doc_id] = (
                idf * frequency * (BM25_K1 + 1.0) / (frequency + norm)
            )
            present[doc_id] = True
        term_weights[token] = weights
        term_documents[token] = present

    for query_id, query in enumerate(queries):
        query_tokens = set(tokenize(query))
        for token in query_tokens:
            weights = term_weights.get(token)
            if weights is not None:
                scores[query_id] += weights
                if token in rare_terms:
                    rare_match[query_id] |= term_documents[token]

    empty_docs = sorted(set(range(len(texts))) - set(usable_docs))
    if empty_docs:
        scores[:, empty_docs] = np.nan

    return scores, rare_match


# ---------------------------------------------------------------------
# Ranks
# ---------------------------------------------------------------------
def t2v_ranks(sim, owner):
    """
    sim: captions x videos. owner[i] = column of caption i's video.
    """
    target = sim[np.arange(len(owner)), owner][:, None]

    return (sim >= target).sum(axis=1)


def v2t_ranks(sim, owner):
    """
    For each video: 1 + number of OTHER videos' captions scoring >= its
    best own caption.
    """
    ranks = np.empty(sim.shape[1], dtype=np.int64)

    for v in range(sim.shape[1]):
        column = sim[:, v]
        own = owner == v
        best_own = column[own].max()
        ranks[v] = 1 + int(np.sum(column[~own] >= best_own))

    return ranks


def print_metrics(metrics):
    print(f"{'Task':<8}{'N':>8}{'R@1':>8}{'R@5':>8}{'R@10':>8}{'MRR':>8}{'MdR':>8}{'MeanR':>9}")

    for name, m in metrics.items():
        print(
            f"{name:<8}{m['queries']:>8}"
            f"{m['R@1'] * 100:>7.2f}%"
            f"{m['R@5'] * 100:>7.2f}%"
            f"{m['R@10'] * 100:>7.2f}%"
            f"{m['MRR']:>8.4f}"
            f"{m['MdR']:>8.1f}"
            f"{m['MeanRank']:>9.2f}"
        )


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------
def evaluate(args):
    print("=" * 70)
    print("MSVD EVALUATION (VLM + OCR/audio text fusion)")
    print("=" * 70)

    records = load_records(args.json)
    print(f"Test videos in JSON: {len(records)}")

    vectors, missing, embed_dim = load_video_vectors(
        args.index, args.metadata, [r["video_id"] for r in records]
    )

    if missing:
        print(
            f"WARNING: {len(missing)} test videos are not in the FAISS index "
            f"(failed to encode?), removed from queries and candidates."
        )
        missing_set = set(missing)
        records = [r for r in records if r["video_id"] not in missing_set]

    if not records:
        raise RuntimeError("No test video was found in the FAISS index.")

    if args.limit is not None:
        records = records[:args.limit]

    if args.first_caption:
        for r in records:
            r["captions"] = r["captions"][:1]

    video_ids = [r["video_id"] for r in records]
    video_matrix = np.stack([vectors[v] for v in video_ids]).astype(np.float32)

    captions, owner = [], []
    for v, r in enumerate(records):
        captions.extend(r["captions"])
        owner.extend([v] * len(r["captions"]))
    owner = np.asarray(owner, dtype=np.int64)

    protocol = "first caption per video" if args.first_caption else "all captions"
    print(
        f"Candidates: {len(video_ids)} videos   Queries: {len(captions)} ({protocol})   "
        f"Embedding: {embed_dim}-D"
    )

    start_time = time.time()
    cache_file = None if args.no_cache else args.cache
    caption_emb = encode_captions(captions, embed_dim, args.batch_size, cache_file)
    vlm_scores = caption_emb @ video_matrix.T

    raw_scores = {"vlm": vlm_scores}
    bonuses = {}
    source_files = {}
    source_status = {}
    rare_terms = rare_caption_terms(captions, args.rare_ratio)

    for source, path, field, min_score in (
        ("ocr", args.ocr, "ocr", args.ocr_min_score),
        ("audio", args.audio, "audio", args.audio_min_score),
    ):
        if (source == "ocr" and args.no_ocr) or (source == "audio" and args.no_audio):
            continue

        texts, missing_text_ids = load_source_texts(path, video_ids, field)
        if missing_text_ids:
            print(
                f"WARNING: {len(missing_text_ids)} videos have no {source.upper()} "
                "metadata entry; treating them as empty."
            )
        usable_texts = sum(bool(text) for text in texts)
        source_status[source] = {
            "metadata": str(path),
            "videos_with_text": usable_texts,
            "videos_missing_metadata": len(missing_text_ids),
        }
        print(f"{source.upper()} text: {usable_texts}/{len(video_ids)} videos")

        source_scores, rare_match = bm25_scores(
            captions, texts, rare_terms, source.upper()
        )
        raw_scores[source] = source_scores
        bonuses[source] = confidence_bonus(source_scores, rare_match, min_score)
        source_files[source] = str(path)

        if not usable_texts:
            print(
                f"WARNING: no usable {source.upper()} text; "
                f"{source.upper()} will not affect the fused ranking."
            )

    fused_scores = zscore_per_query(vlm_scores)
    if "ocr" in bonuses:
        fused_scores += args.ocr_bonus_weight * bonuses["ocr"]
    if "audio" in bonuses:
        fused_scores += args.audio_bonus_weight * bonuses["audio"]

    score_matrices = {"vlm": vlm_scores, "fusion": fused_scores}
    score_matrices.update(
        {source: raw_scores[source] for source in bonuses}
    )
    ranks_by_source = {}
    metrics_by_source = {}

    for source, scores in score_matrices.items():
        ranked_scores = np.nan_to_num(scores, nan=-np.inf)
        source_ranks = {
            "t2v": t2v_ranks(ranked_scores, owner),
            "v2t": v2t_ranks(ranked_scores, owner),
        }
        ranks_by_source[source] = source_ranks
        if source == "vlm" or source == "fusion" or source_status.get(
            source, {}
        ).get("videos_with_text", 0):
            metrics_by_source[source] = {
                task: calculate_metrics(task_ranks)
                for task, task_ranks in source_ranks.items()
            }

    ranks = ranks_by_source["fusion"]
    metrics = metrics_by_source["fusion"]

    elapsed = time.time() - start_time

    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    for source, source_metrics in metrics_by_source.items():
        print(f"\n{source.upper()}")
        print_metrics(source_metrics)

    helped = int(np.sum(ranks["t2v"] < ranks_by_source["vlm"]["t2v"]))
    hurt = int(np.sum(ranks["t2v"] > ranks_by_source["vlm"]["t2v"]))
    print(f"\nFusion vs VLM (t2v): improved {helped} captions, worsened {hurt}.")

    print("\nt2v rank distribution:")
    for threshold in [t for t in (1, 5, 10, 50, 100) if t < len(video_ids)] + [len(video_ids)]:
        count = int(np.sum(ranks["t2v"] <= threshold))
        print(
            f"  Rank <= {threshold:4d}: "
            f"{count:6d}/{len(captions)} ({100.0 * count / len(captions):6.2f}%)"
        )

    # Hardest videos: mean t2v rank of their captions.
    mean_rank_per_video = np.bincount(owner, weights=ranks["t2v"]) / np.bincount(owner)
    print("\nHardest videos (mean t2v rank over their captions):")
    for v in np.argsort(-mean_rank_per_video)[:10]:
        print(f"  {video_ids[v]:<28}{mean_rank_per_video[v]:>8.1f}   \"{records[v]['captions'][0]}\"")

    # -----------------------------------------------------------------
    # Detailed results
    # -----------------------------------------------------------------
    results = []

    for q, caption in enumerate(captions):
        top = np.argsort(-fused_scores[q], kind="stable")[:TOP_K_SAVED]
        top_results = []
        for candidate in top:
            item = {
                "video_id": video_ids[candidate],
                "score": round(float(fused_scores[q, candidate]), 4),
                "vlm_cosine": round(float(vlm_scores[q, candidate]), 4),
            }
            for source in bonuses:
                raw_score = raw_scores[source][q, candidate]
                item[f"{source}_bm25"] = (
                    round(float(raw_score), 4) if np.isfinite(raw_score) else None
                )
                item[f"{source}_bonus"] = round(
                    float(bonuses[source][q, candidate]), 4
                )
            top_results.append(item)

        results.append(
            {
                "query_index": q,
                "video_id": video_ids[owner[q]],
                "query": caption,
                "rank": int(ranks["t2v"][q]),
                f"top_{TOP_K_SAVED}": top_results,
            }
        )

    output_file = args.output or (
        MSVD_DIR
        / ("evaluation_msvd_first_caption_results.json" if args.first_caption
           else "evaluation_msvd_results.json")
    )

    output = {
        "evaluation": {
            "dataset": "MSVD (test, official split)",
            "candidate_source": str(args.json),
            "protocol": protocol,
            "candidate_videos": len(video_ids),
            "queries": len(captions),
            "model": MODEL_NAME,
            "embedding_dimension": embed_dim,
            "video_instruction": VIDEO_INSTRUCTION,
            "score": (
                "z-score(VLM cosine) + OCR/audio confidence bonuses; "
                "each bonus = weight * max(0, BM25 - min_score) for a rare-word match"
            ),
            "fusion": {
                "ocr_bonus_weight": None if args.no_ocr else args.ocr_bonus_weight,
                "ocr_min_score": None if args.no_ocr else args.ocr_min_score,
                "audio_bonus_weight": None if args.no_audio else args.audio_bonus_weight,
                "audio_min_score": None if args.no_audio else args.audio_min_score,
                "rare_ratio": args.rare_ratio,
            },
            "rank": "t2v: #videos with score >= target; "
                    "v2t: 1 + #other captions with score >= best own caption",
            "files": {
                "index": str(args.index),
                "metadata": str(args.metadata),
                **source_files,
            },
        },
        "metrics": metrics,
        "source_metrics": metrics_by_source,
        "source_status": source_status,
        "fusion_vs_vlm_t2v": {"improved": helped, "worsened": hurt},
        "timing": {"encoding_and_scoring_seconds": elapsed},
        "per_video_mean_t2v_rank": {
            video_ids[v]: round(float(mean_rank_per_video[v]), 2)
            for v in range(len(video_ids))
        },
        "results": results,
    }

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nDetailed results saved to:\n{output_file}")

    return metrics


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Evaluate Qwen3-VL with optional OCR/audio text fusion on MSVD."
    )
    parser.add_argument("--json", type=Path, default=JSON_FILE)
    parser.add_argument("--index", type=Path, default=INDEX_FILE)
    parser.add_argument("--metadata", type=Path, default=METADATA_FILE)
    parser.add_argument("--ocr", type=Path, default=OCR_FILE)
    parser.add_argument("--audio", type=Path, default=AUDIO_FILE)
    parser.add_argument("--no-ocr", action="store_true", help="Disable OCR fusion.")
    parser.add_argument(
        "--no-audio", action="store_true", help="Disable audio transcript fusion."
    )
    parser.add_argument(
        "--ocr-bonus-weight", type=float, default=DEFAULT_OCR_BONUS_WEIGHT
    )
    parser.add_argument(
        "--audio-bonus-weight", type=float, default=DEFAULT_AUDIO_BONUS_WEIGHT
    )
    parser.add_argument("--ocr-min-score", type=float, default=DEFAULT_OCR_MIN_SCORE)
    parser.add_argument(
        "--audio-min-score", type=float, default=DEFAULT_AUDIO_MIN_SCORE
    )
    parser.add_argument("--rare-ratio", type=float, default=DEFAULT_RARE_RATIO)
    parser.add_argument(
        "--first-caption",
        action="store_true",
        help="One query per video (its first caption) instead of all captions.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Caption embedding batch size. Reduce to 4 or 2 if VRAM is insufficient.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N videos for a quick test.",
    )
    parser.add_argument("--cache", type=Path, default=CACHE_FILE)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--output", type=Path, default=None)

    args = parser.parse_args()

    for name in ("json", "index", "metadata"):
        path = getattr(args, name)
        if not path.exists():
            raise FileNotFoundError(f"--{name} not found: {path}")
    for name, disabled in (("ocr", args.no_ocr), ("audio", args.no_audio)):
        path = getattr(args, name)
        if not disabled and not path.exists():
            raise FileNotFoundError(
                f"--{name} not found: {path}. Run the corresponding "
                "processing script first, or disable it with --no-"
                f"{name}."
            )

    evaluate(args)


if __name__ == "__main__":
    main()
