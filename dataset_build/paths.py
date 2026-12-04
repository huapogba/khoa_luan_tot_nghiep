from pathlib import Path


ROOT = Path(__file__).resolve().parent
PREPARATION_DIR = ROOT / "preparation"
TSV_DIR = PREPARATION_DIR / "tsv"
RAW_DIR = ROOT / "raw"
CLIPS_DIR = ROOT / "clips"
PROCESSING_DIR = ROOT / "processing"
JSON_DIR = PROCESSING_DIR / "json"
EVALUATION_DIR = ROOT / "evaluate"
EVALUATION_RESULTS_DIR = EVALUATION_DIR / "results"
CLIPS_JSON = JSON_DIR / "clips.json"
