import gc
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset_build.evaluate.evaluate_queries import (  # noqa: E402
    ASR_FILE,
    BM25,
    OCR_FILE,
    QUERY_INSTRUCTION,
    RRF_K,
    TEXT_BATCH,
    VIDEO_EMB,
    VIDEO_META,
    l2norm,
    minmax_rows,
)
from dataset_build.paths import CLIPS_DIR, EVALUATION_RESULTS_DIR  # noqa: E402


RERANK_TOP_K = 50
RERANK_ALPHA = 0.6
BONUS_WEIGHT = 0.3
BONUS_MIN = 0.3

_search_lock = threading.Lock()
_corpus = None
_embedding_model = None
_video_reranker = None
_reranker_scores = {}


class SearchRequestError(ValueError):
    pass


class SearchExecutionError(RuntimeError):
    pass


def _read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _load_corpus():
    global _corpus
    if _corpus is not None:
        return _corpus

    required = (VIDEO_EMB, VIDEO_META, OCR_FILE, ASR_FILE)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SearchExecutionError("Missing dataset_build search files: " + ", ".join(missing))

    embeddings = l2norm(np.load(VIDEO_EMB).astype(np.float32))
    metadata = _read_json(VIDEO_META)
    if len(metadata) != len(embeddings):
        raise SearchExecutionError("metadata_qwen3vl.json and embeddings_768.npy have different row counts")

    clip_ids = [str(item.get("video_id", "")) for item in metadata]
    if any(not clip_id or Path(clip_id).name != clip_id for clip_id in clip_ids):
        raise SearchExecutionError("Invalid video_id in metadata_qwen3vl.json")
    if len(set(clip_ids)) != len(clip_ids):
        raise SearchExecutionError("metadata_qwen3vl.json contains duplicate video_id values")

    ocr_data = _read_json(OCR_FILE)
    asr_data = _read_json(ASR_FILE)
    ocr_docs = [(ocr_data.get(clip_id, {}).get("ocr") or "").strip() for clip_id in clip_ids]
    asr_docs = [(asr_data.get(clip_id, {}).get("asr") or "").strip() for clip_id in clip_ids]

    _corpus = {
        "embeddings": embeddings,
        "metadata": metadata,
        "clip_ids": clip_ids,
        "ocr_docs": ocr_docs,
        "asr_docs": asr_docs,
        "bm25_ocr": BM25(ocr_docs),
        "bm25_asr": BM25(asr_docs),
    }
    return _corpus


def _release_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        return
    _embedding_model = None
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _release_video_reranker():
    global _video_reranker
    if _video_reranker is None:
        return
    _video_reranker = None
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _get_embedding_model():
    global _embedding_model
    if _video_reranker is not None:
        _release_video_reranker()
    if _embedding_model is None:
        try:
            from dataset_build.processing.video_processing import load_model

            _embedding_model = load_model()
        except (ImportError, OSError, RuntimeError) as exc:
            raise SearchExecutionError(f"Could not load Qwen3-VL embedding model: {exc}") from exc
    return _embedding_model


def _encode(model, texts, prompt):
    texts = list(texts)
    dimension = _load_corpus()["embeddings"].shape[1]
    result = np.zeros((len(texts), dimension), dtype=np.float32)
    nonempty = [index for index, text in enumerate(texts) if text]
    if nonempty:
        try:
            encoded = np.asarray(
                model.encode(
                    [texts[index] for index in nonempty],
                    prompt=prompt,
                    batch_size=TEXT_BATCH,
                    show_progress_bar=False,
                ),
                dtype=np.float32,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise SearchExecutionError(f"Qwen3-VL text encoding failed: {exc}") from exc
        if encoded.shape != (len(nonempty), dimension):
            raise SearchExecutionError(
                f"Text encoder returned shape {encoded.shape}; expected {(len(nonempty), dimension)}"
            )
        result[nonempty] = encoded
    return l2norm(result)


def _rank_descending(scores):
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), dtype=np.int64)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def _component_scores(query, corpus, modes):
    selected = {}

    for mode in ("ocr", "asr"):
        if mode in modes:
            bm25_scores = corpus[f"bm25_{mode}"].scores(query).astype(np.float32)
            selected[mode] = minmax_rows(bm25_scores.reshape(1, -1))[0]

    if "vlm" in modes:
        model = _get_embedding_model()
        query_embedding = _encode(model, [query], QUERY_INSTRUCTION)[0]
        selected["vlm"] = corpus["embeddings"] @ query_embedding

    return selected


def _text_bonus(query, corpus, mode):
    bm25_scores = corpus[f"bm25_{mode}"].scores(query).astype(np.float32)
    best = float(bm25_scores.max()) if len(bm25_scores) else 0.0
    relative = bm25_scores / (best if best > 0 else 1.0)
    return np.where((relative >= BONUS_MIN) & (bm25_scores > 0), relative, 0.0)


def _fuse_selected_scores(query, corpus, modes, component_scores):
    if "vlm" in modes:
        if len(modes) == 1:
            return component_scores["vlm"]
        score = minmax_rows(component_scores["vlm"].reshape(1, -1))[0]
        for mode in ("ocr", "asr"):
            if mode in modes:
                score = score + BONUS_WEIGHT * _text_bonus(query, corpus, mode)
        return score

    if len(modes) == 1:
        return component_scores[modes[0]]

    fused = np.zeros(len(corpus["clip_ids"]), dtype=np.float32)
    for mode in modes:
        weight = 1.0 if mode == "vlm" else BONUS_WEIGHT
        fused += weight / (RRF_K + _rank_descending(component_scores[mode]))
    return fused


def _video_reranker_helpers():
    try:
        from dataset_build.evaluate.evaluate_rankers import (
            RerankFailures,
            extract_frames,
            load_frames,
            load_reranker_video,
            rerank_pairs_video,
        )
    except (ImportError, OSError, RuntimeError) as exc:
        raise SearchExecutionError(f"Could not load video reranker dependencies: {exc}") from exc
    return RerankFailures, extract_frames, load_frames, load_reranker_video, rerank_pairs_video


def _get_video_reranker(load_reranker_video):
    global _video_reranker
    if _embedding_model is not None:
        _release_embedding_model()
    if _video_reranker is None:
        args = SimpleNamespace(max_video_tokens=512, no_vision_cache=False, vision_cache_size=64)
        try:
            _video_reranker, _ = load_reranker_video(args)
        except (ImportError, OSError, RuntimeError) as exc:
            raise SearchExecutionError(f"Could not load Qwen3-VL video reranker: {exc}") from exc
    return _video_reranker


def _score_reranker(query, candidate_indices, corpus):
    RerankFailures, extract_frames, load_frames, load_reranker_video, rerank_pairs_video = (
        _video_reranker_helpers()
    )
    frame_root = EVALUATION_RESULTS_DIR / "rerank_frames" / "f16_fps1_s640"
    uncached = [
        index for index in candidate_indices
        if (query, corpus["clip_ids"][index]) not in _reranker_scores
    ]

    for index in uncached:
        clip_id = corpus["clip_ids"][index]
        clip_path = (CLIPS_DIR / f"{clip_id}.mp4").resolve()
        if CLIPS_DIR.resolve() not in clip_path.parents or not clip_path.is_file():
            raise SearchExecutionError(f"Dataset clip is missing or outside dataset_build/clips: {clip_id}")

        frame_dir = frame_root / clip_id
        if not (frame_dir / "meta.json").is_file():
            try:
                extract_frames(clip_path, frame_dir, fps=1.0, max_frames=16, frame_size=640)
            except (OSError, RuntimeError) as exc:
                raise SearchExecutionError(f"Could not prepare reranker frames for {clip_id}: {exc}") from exc

    if uncached:
        reranker = _get_video_reranker(load_reranker_video)
        videos = [load_frames(frame_root / corpus["clip_ids"][index]) for index in uncached]
        scores = rerank_pairs_video(reranker, query, videos, RerankFailures())
        if not np.isfinite(scores).all():
            raise SearchExecutionError("Video reranker failed to score one or more candidate clips")
        for index, score in zip(uncached, scores):
            _reranker_scores[(query, corpus["clip_ids"][index])] = float(score)

    return np.asarray(
        [_reranker_scores[(query, corpus["clip_ids"][index])] for index in candidate_indices],
        dtype=np.float32,
    )


def _score_breakdown(index, component_scores, reranker_scores=None, reranked_indices=None):
    values = {
        mode: round(float(scores[index]), 6)
        for mode, scores in component_scores.items()
    }
    if reranker_scores is not None:
        value = reranker_scores.get(index) if index in reranked_indices else None
        values["reranker"] = round(float(value), 6) if value is not None else None
    return values


def search_dataset(query, modes, page=1, page_size=20):
    if not isinstance(query, str):
        raise SearchRequestError("query must be a string")
    query = query.strip()
    if not query:
        raise SearchRequestError("A non-empty query is required")
    if not isinstance(modes, list) or not modes:
        raise SearchRequestError("Select at least one scoring method")
    allowed_modes = {"vlm", "ocr", "asr", "reranker"}
    if any(not isinstance(mode, str) or mode not in allowed_modes for mode in modes):
        raise SearchRequestError("Scoring methods must be selected from vlm, ocr, asr, reranker")
    if len(set(modes)) != len(modes):
        raise SearchRequestError("Scoring methods must be selected from vlm, ocr, asr, reranker")
    if not isinstance(page, int) or page < 1:
        raise SearchRequestError("page must be a positive integer")
    if not isinstance(page_size, int) or not 1 <= page_size <= 50:
        raise SearchRequestError("page_size must be between 1 and 50")

    with _search_lock:
        corpus = _load_corpus()
        use_reranker = "reranker" in modes
        base_modes = ["vlm", "ocr", "asr"] if use_reranker else [mode for mode in modes if mode != "reranker"]
        component_scores = _component_scores(query, corpus, base_modes)

        if use_reranker:
            stage1_scores = minmax_rows(component_scores["vlm"].reshape(1, -1))[0]
            for mode in ("ocr", "asr"):
                stage1_scores = stage1_scores + BONUS_WEIGHT * _text_bonus(query, corpus, mode)
            count = min(RERANK_TOP_K, len(corpus["clip_ids"]))
            candidate_indices = np.argsort(-stage1_scores, kind="stable")[:count]
            _release_embedding_model()
            raw_reranker_scores = _score_reranker(query, candidate_indices, corpus)
            reranker_normalized = minmax_rows(raw_reranker_scores.reshape(1, -1))[0]
            stage1_normalized = minmax_rows(stage1_scores[candidate_indices].reshape(1, -1))[0]
            reranked_scores = RERANK_ALPHA * reranker_normalized + (1 - RERANK_ALPHA) * stage1_normalized
            reranked_order = candidate_indices[np.argsort(-reranked_scores, kind="stable")]
            candidate_set = set(int(index) for index in candidate_indices)
            remainder = [
                int(index) for index in np.argsort(-stage1_scores, kind="stable")
                if int(index) not in candidate_set
            ]
            ordered_indices = [int(index) for index in reranked_order] + remainder
            final_scores = {
                int(index): float(reranked_scores[position])
                for position, index in enumerate(candidate_indices)
            }
            final_scores.update({
                index: float(minmax_rows(stage1_scores.reshape(1, -1))[0][index])
                for index in remainder
            })
            reranked_positions = {
                int(index): position for position, index in enumerate(candidate_indices)
            }
            reranker_details = {
                int(index): float(reranker_normalized[position])
                for position, index in enumerate(candidate_indices)
            }
        else:
            selected_modes = [mode for mode in modes if mode != "reranker"]
            final = _fuse_selected_scores(
                query, corpus, selected_modes, component_scores
            )
            ordered_indices = np.argsort(-final, kind="stable").tolist()
            final_scores = {int(index): float(final[index]) for index in ordered_indices}
            reranked_positions = None
            reranker_details = None

        total = len(ordered_indices)
        total_pages = max(1, (total + page_size - 1) // page_size)
        page = min(page, total_pages)
        page_indices = ordered_indices[(page - 1) * page_size: page * page_size]
        results = []
        for index in page_indices:
            record = corpus["metadata"][index]
            video_file = Path(record.get("video") or record.get("path", "")).name
            scores = _score_breakdown(
                index,
                component_scores,
                reranker_details,
                reranked_positions,
            )
            results.append({
                "video": record.get("video_id", video_file),
                "video_url": "/clips/" + quote(video_file),
                "title": record.get("title") or record.get("category") or video_file,
                "start": record.get("start"),
                "end": record.get("end"),
                "duration": record.get("duration"),
                "score": round(final_scores[index], 6),
                "scores": scores,
                "reranked": reranked_positions is not None and index in reranked_positions,
                "summary": " ".join(
                    text for text in (corpus["asr_docs"][index], corpus["ocr_docs"][index]) if text
                )[:400],
                "selected_modes": modes,
            })

        return {
            "query": query,
            "page": page,
            "page_size": page_size,
            "total": total,
            "total_pages": total_pages,
            "selected_modes": modes,
            "reranker": (
                {"type": "video", "top_k": RERANK_TOP_K, "alpha": RERANK_ALPHA}
                if use_reranker else None
            ),
            "results": results,
        }
