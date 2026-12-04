"""Evaluate text->video retrieval on the dataset_build clips, using the reviewed
queries in evaluate/drafts_queries.json.

Methods compared:
  1. vlm               : Qwen3-VL-Embedding-2B, query text vs video embedding
  2. ocr               : OCR text only  (hybrid = dense Qwen text embedding + BM25)   [diagnostic]
  3. asr               : ASR text only  (hybrid = dense Qwen text embedding + BM25)   [diagnostic]
  4. vlm + ocr/asr bonus: VLM is the main score; OCR/ASR only ADD a bonus when the clip's
                          text matches the query (no text / no match -> +0)
  5. vlm+ocr+asr (rrf) : Reciprocal Rank Fusion of 1, 2, 3 (reference)

Metrics: R@1, R@5, R@10, MRR, MedR, reported overall and split by the query's
"source" label (visual / speech / ocr).

Run video_processing.py first (it writes embeddings and metadata to processing/json/).

Usage:
    python -m dataset_build.evaluate.evaluate_queries
    python -m dataset_build.evaluate.evaluate_queries --w-vlm 1.0 --w-ocr 0.5 --w-asr 0.5
"""

import argparse
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from dataset_build.paths import (
    EVALUATION_DIR,
    EVALUATION_RESULTS_DIR,
    JSON_DIR,
    ROOT,
)

QUERIES = EVALUATION_DIR / "drafts_queries.json"
OCR_FILE = JSON_DIR / "drafts_ocr_vietocr.json"
ASR_FILE = JSON_DIR / "drafts_asr.json"
VIDEO_EMB = JSON_DIR / "embeddings_768.npy"
VIDEO_META = JSON_DIR / "metadata_qwen3vl.json"
OUT_JSON = EVALUATION_RESULTS_DIR / "eval_queries_results.json"

# Query instruction for Qwen3-VL-Embedding (English recommended even for Vietnamese text).
QUERY_INSTRUCTION = "Retrieve videos relevant to the user's query."
DOC_INSTRUCTION = "Represent the text for retrieval."
TEXT_BATCH = 16
KS = (1, 5, 10)
RRF_K = 60


# =========================
# Data
# =========================
def load_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_queries(path: Path, valid_ids: set[str]) -> list[dict]:
    queries, skipped = [], 0
    for clip_id, entry in load_json(path).items():
        for q in entry.get("queries", []):
            text = (q.get("text") or "").strip()
            if not text:
                continue
            if clip_id not in valid_ids:
                skipped += 1
                continue
            queries.append({"text": text, "gt": clip_id, "source": q.get("source", "unknown")})
    if skipped:
        print(f"[WARN] bỏ qua {skipped} query vì clip không có trong video index")
    return queries


# =========================
# BM25 (Vietnamese syllables, accent-insensitive because OCR often loses diacritics)
# =========================
def strip_accents(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def tokenize(text: str) -> list[str]:
    syll = re.findall(r"\w+", strip_accents(text.lower()))
    return syll + [f"{a}_{b}" for a, b in zip(syll, syll[1:])]  # unigrams + bigrams (VN words are often 2 syllables)


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(d)) for d in docs]
        self.lens = np.array([sum(d.values()) for d in self.docs], dtype=np.float32)
        self.avgdl = float(self.lens.mean()) or 1.0
        df = Counter(t for d in self.docs for t in d)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.docs), dtype=np.float32)
        terms = [t for t in set(tokenize(query)) if t in self.idf]
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in terms:
                tf = d.get(t)
                if tf:
                    s += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avgdl))
            out[i] = s
        return out


# =========================
# Scoring helpers
# =========================
def l2norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


def minmax_rows(s: np.ndarray) -> np.ndarray:
    lo, hi = s.min(axis=1, keepdims=True), s.max(axis=1, keepdims=True)
    rng = hi - lo
    rng[rng == 0] = 1.0
    return (s - lo) / rng


def ranks_from_scores(s: np.ndarray) -> np.ndarray:
    """rank[q, d] = 1-based position of doc d in query q's ranking."""
    order = np.argsort(-s, axis=1, kind="stable")
    ranks = np.empty_like(order)
    rows = np.arange(s.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, s.shape[1] + 1)[None, :]
    return ranks


def gt_ranks(scores: np.ndarray, gt_idx: np.ndarray) -> np.ndarray:
    # rank of the ground-truth = 1 + number of docs scored strictly higher (ties favour nobody: count ties as worse)
    gt_scores = scores[np.arange(len(gt_idx)), gt_idx][:, None]
    higher = (scores > gt_scores).sum(axis=1)
    ties = (scores == gt_scores).sum(axis=1) - 1
    return 1 + higher + ties


def metrics(ranks: np.ndarray) -> dict:
    out = {f"R@{k}": float((ranks <= k).mean() * 100) for k in KS}
    out["MRR"] = float((1.0 / ranks).mean() * 100)
    out["MedR"] = float(np.median(ranks))
    out["n"] = int(len(ranks))
    return out


# =========================
# Main
# =========================
def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate VLM-only vs VLM+OCR+ASR retrieval")
    p.add_argument("--queries", type=Path, default=QUERIES)
    p.add_argument("--w-vlm", type=float, default=1.0)
    p.add_argument("--w-ocr", type=float, default=0.3, help="max bonus OCR can add (VLM score is in [0,1])")
    p.add_argument("--w-asr", type=float, default=0.3, help="max bonus ASR can add (VLM score is in [0,1])")
    p.add_argument("--w-dense", type=float, default=0.5, help="dense vs BM25 mix inside OCR/ASR (1 = dense only)")
    p.add_argument("--bonus-min", type=float, default=0.3,
                   help="only give a bonus when BM25 >= this fraction of the best BM25 for the query")
    p.add_argument("--out", type=Path, default=OUT_JSON)
    args = p.parse_args()

    # ---- corpus (row order = video index)
    video_emb = l2norm(np.load(VIDEO_EMB).astype(np.float32))
    meta = load_json(VIDEO_META)
    clip_ids = [m["video_id"] for m in meta]
    assert len(clip_ids) == len(video_emb), "metadata và embeddings không khớp số dòng"
    id2idx = {c: i for i, c in enumerate(clip_ids)}

    ocr_data, asr_data = load_json(OCR_FILE), load_json(ASR_FILE)
    ocr_docs = [(ocr_data.get(c, {}).get("ocr") or "").strip() for c in clip_ids]
    asr_docs = [(asr_data.get(c, {}).get("asr") or "").strip() for c in clip_ids]
    print(f"Corpus: {len(clip_ids)} clips | OCR rỗng: {sum(not d for d in ocr_docs)} | ASR rỗng: {sum(not d for d in asr_docs)}")

    queries = load_queries(args.queries, set(id2idx))
    q_texts = [q["text"] for q in queries]
    gt_idx = np.array([id2idx[q["gt"]] for q in queries])
    print(f"Queries: {len(queries)} | {dict(Counter(q['source'] for q in queries))}")

    # ---- encode text with the same model/dim as the video index
    from dataset_build.processing.video_processing import EMBED_DIM, load_model

    model = load_model()
    assert video_emb.shape[1] == EMBED_DIM, f"video emb dim {video_emb.shape[1]} != EMBED_DIM {EMBED_DIM}"

    def encode(texts: list[str], prompt: str) -> np.ndarray:
        emb = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
        nonempty = [i for i, t in enumerate(texts) if t]
        if nonempty:
            out = model.encode([texts[i] for i in nonempty], prompt=prompt, batch_size=TEXT_BATCH, show_progress_bar=True)
            emb[nonempty] = np.asarray(out, dtype=np.float32)
        return l2norm(emb)  # empty docs stay all-zero -> cosine 0

    print("Encoding queries ...")
    q_emb = encode(q_texts, QUERY_INSTRUCTION)
    print("Encoding OCR docs ...")
    ocr_emb = encode(ocr_docs, DOC_INSTRUCTION)
    print("Encoding ASR docs ...")
    asr_emb = encode(asr_docs, DOC_INSTRUCTION)

    # ---- raw scores [Q, N]
    s_vlm = q_emb @ video_emb.T
    bm25_ocr, bm25_asr = BM25(ocr_docs), BM25(asr_docs)
    s_ocr_bm25 = np.stack([bm25_ocr.scores(t) for t in q_texts])
    s_asr_bm25 = np.stack([bm25_asr.scores(t) for t in q_texts])

    wd = args.w_dense
    s_ocr_dense, s_asr_dense = q_emb @ ocr_emb.T, q_emb @ asr_emb.T
    s_ocr = wd * minmax_rows(s_ocr_dense) + (1 - wd) * minmax_rows(s_ocr_bm25)
    s_asr = wd * minmax_rows(s_asr_dense) + (1 - wd) * minmax_rows(s_asr_bm25)

    def bonus(bm25: np.ndarray, dense: np.ndarray) -> np.ndarray:
        """Bonus in [0, 1], non-zero ONLY where the clip's text really matches the query:
        BM25 relative to the best doc for that query must be >= --bonus-min. Clips with no
        OCR/ASR text or no matching words get exactly 0 (no bonus)."""
        best = bm25.max(axis=1, keepdims=True)
        best[best == 0] = 1.0
        rel = bm25 / best                                   # 1.0 = best lexical match for this query
        gate = rel >= args.bonus_min
        strength = wd * np.clip(dense, 0, 1) + (1 - wd) * rel
        return np.where(gate & (bm25 > 0), strength, 0.0)

    b_ocr = bonus(s_ocr_bm25, s_ocr_dense)
    b_asr = bonus(s_asr_bm25, s_asr_dense)
    print(f"Bonus coverage (query, clip) pairs có bonus: OCR {np.mean(b_ocr > 0):.2%} | ASR {np.mean(b_asr > 0):.2%}")

    # VLM is the main score (min-max per query -> [0,1], same ranking as raw cosine); OCR/ASR only ADD.
    s_vlm_n = minmax_rows(s_vlm)
    s_bonus = args.w_vlm * s_vlm_n + args.w_ocr * b_ocr + args.w_asr * b_asr

    weights = {"vlm": args.w_vlm, "ocr": args.w_ocr, "asr": args.w_asr}
    parts = {"vlm": s_vlm, "ocr": s_ocr, "asr": s_asr}
    s_rrf = sum(w / (RRF_K + ranks_from_scores(parts[k])) for k, w in weights.items() if w > 0)

    methods = {
        "vlm only": s_vlm,
        "ocr only": s_ocr,
        "asr only": s_asr,
        "vlm + ocr bonus": args.w_vlm * s_vlm_n + args.w_ocr * b_ocr,
        "vlm + asr bonus": args.w_vlm * s_vlm_n + args.w_asr * b_asr,
        "vlm+ocr+asr (bonus)": s_bonus,
        "vlm+ocr+asr (rrf)": s_rrf,
    }

    # ---- metrics overall + per query source
    sources = sorted({q["source"] for q in queries})
    src_arr = np.array([q["source"] for q in queries])
    results = defaultdict(dict)
    per_query = {}
    for name, s in methods.items():
        r = gt_ranks(s, gt_idx)
        per_query[name] = r.tolist()
        results[name]["all"] = metrics(r)
        for src in sources:
            results[name][src] = metrics(r[src_arr == src])

    # ---- print
    cols = ["R@1", "R@5", "R@10", "MRR", "MedR"]
    for split in ["all"] + sources:
        n = results["vlm only"][split]["n"]
        print(f"\n=== {split} (n={n}) ===")
        print(f"{'method':<24}" + "".join(f"{c:>8}" for c in cols))
        for name in methods:
            m = results[name][split]
            print(f"{name:<24}" + "".join(f"{m[c]:>8.2f}" if c != "MedR" else f"{m[c]:>8.1f}" for c in cols))

    # ---- save
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump({
            "config": {"weights": weights, "w_dense": wd, "bonus_min": args.bonus_min, "rrf_k": RRF_K,
                       "query_instruction": QUERY_INSTRUCTION, "n_clips": len(clip_ids)},
            "results": results,
            "per_query": [
                {**q, **{f"rank[{name}]": per_query[name][i] for name in methods}}
                for i, q in enumerate(queries)
            ],
        }, f, ensure_ascii=False, indent=2)
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
