"""Evaluate retrieval using the locally saved 4-bit Qwen3-VL-Reranker."""

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset_build.evaluate import evaluate_rankers

MODEL_DIR = (
    Path(__file__).resolve().parents[1]
    / "quantization"
    / "qwen3-vl-reranker-2b-4bit-retry2"
).resolve()
RESULTS_DIR = evaluate_rankers.EVALUATION_RESULTS_DIR / "qwen3-vl-reranker-2b-4bit"

if not (MODEL_DIR / "modules.json").is_file():
    raise FileNotFoundError(f"Quantized reranker checkpoint not found: {MODEL_DIR}")

evaluate_rankers.RERANKER_VIDEO = str(MODEL_DIR)
evaluate_rankers.EVALUATION_RESULTS_DIR = RESULTS_DIR
evaluate_rankers.OUT_JSON = RESULTS_DIR / "eval_rerank_results.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--reranker", choices=["video"], default="video")
    parser.parse_known_args()
    print(f"Using 4-bit reranker: {MODEL_DIR}")
    evaluate_rankers.main()
