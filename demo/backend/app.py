from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from pathlib import Path

from dataset_search import SearchExecutionError, SearchRequestError, search_dataset
from dataset_build.paths import CLIPS_DIR

FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"
BACKEND_DATA_DIR = Path(__file__).resolve().parent / "data"

app = Flask(
    __name__,
    static_folder=str(FRONTEND_DIR),
    static_url_path="",
)
CORS(app)
DATASET_CLIPS_DIR = CLIPS_DIR


@app.route("/dataset/search", methods=["POST"])
def dataset_search_route():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "A JSON request body is required"}), 400

    try:
        page = int(payload.get("page", 1))
        page_size = int(payload.get("page_size", 20))
    except (TypeError, ValueError):
        return jsonify({"error": "page and page_size must be integers"}), 400

    try:
        result = search_dataset(
            query=payload.get("query", ""),
            modes=payload.get("modes"),
            page=page,
            page_size=page_size,
        )
    except SearchRequestError as exc:
        return jsonify({"error": str(exc)}), 400
    except SearchExecutionError as exc:
        app.logger.exception("Dataset search failed")
        return jsonify({"error": str(exc)}), 503

    return jsonify(result)


@app.route("/dataset/info", methods=["GET"])
def dataset_info_route():
    try:
        from dataset_search import _load_corpus

        corpus = _load_corpus()
    except SearchExecutionError as exc:
        app.logger.exception("Could not load dataset information")
        return jsonify({"error": str(exc)}), 503

    return jsonify({
        "clip_count": len(corpus["clip_ids"]),
        "embedding_dimension": int(corpus["embeddings"].shape[1]),
        "ocr_count": sum(bool(text) for text in corpus["ocr_docs"]),
        "asr_count": sum(bool(text) for text in corpus["asr_docs"]),
    })


@app.route("/clips/<path:filename>")
def serve_dataset_clip(filename):
    return send_from_directory(DATASET_CLIPS_DIR, filename)

# ==========================
# SERVE STATIC FILES
# ==========================
@app.route("/data/<path:filename>")
def serve_data(filename):
    return send_from_directory(BACKEND_DATA_DIR, filename)


@app.route("/")
def home():
    return send_from_directory(FRONTEND_DIR, "index.html")


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        use_reloader=False,
        threaded=True
    )