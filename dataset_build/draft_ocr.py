r"""
Bước 5b - nháp OCR (chữ trên màn hình) cho từng clip bằng PaddleOCR, tiếng Việt.

Chạy TRONG DOCKER (PaddleOCR ở môi trường Python chính đang lỗi protobuf):
    docker compose -f dataset_build\docker-compose.ocr.yml run --rm ocr-vn
    docker compose -f dataset_build\docker-compose.ocr.yml run --rm ocr-vn python dataset_build/draft_ocr.py --limit 5

Input : clips.json, raw/<source_id>.mp4  (đọc từ video gốc, nét hơn clip 360p)
Output: drafts_ocr.json
    { "<video_id>": {
        "ocr": "các dòng chữ đã khử trùng lặp, mỗi dòng một dòng",
        "ocr_lines": [{"text", "score", "first_seen", "frames"}] } }
          first_seen : giây (trong clip) lần đầu thấy dòng chữ
          frames     : số frame có dòng chữ này (chữ xuất hiện lâu -> quan trọng)

- Lấy 1 frame mỗi FRAME_STEP giây trong [start, end] của clip, phóng to UPSCALE lần.
- Bỏ dòng có độ tin cậy < MIN_SCORE hoặc quá ngắn.
- Gộp các dòng giống nhau giữa các frame (so khớp mờ, tỉ lệ >= DEDUP_RATIO).
- Chạy lại được: clip đã có sẽ bỏ qua (--overwrite để làm lại).
"""

import argparse
import difflib
import json
import os
import re
import subprocess
import tempfile
import time
import unicodedata
from pathlib import Path

import cv2
from paddleocr import PaddleOCR

HERE = Path(__file__).resolve().parent
CLIPS_JSON = HERE / "clips.json"
RAW_DIR = HERE / "raw"
CLIPS_DIR = HERE / "clips"
OUTPUT = HERE / "drafts_ocr.json"

FRAME_STEP = 2.0      # giây giữa 2 frame
UPSCALE = 2.0         # phóng to frame trước OCR (chữ nhỏ ở 360/480p)
MIN_SCORE = 0.6
MIN_CHARS = 2
DEDUP_RATIO = 0.85
SAVE_EVERY = 10


def load_json(path, default):
    if path.exists():
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    tmp.replace(path)


def norm(text):
    text = unicodedata.normalize("NFC", text).casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def read_frames(video_path, start, end):
    """[(giây trong clip, frame BGR đã phóng to)]

    Lấy frame bằng ffmpeg CLI thay vì cv2.VideoCapture: OpenCV trong image
    không giải mã được AV1 (một nửa video gốc), còn ffmpeg có libaom-av1.
    """
    first = start + FRAME_STEP / 2
    if first >= end:
        return []
    frames = []
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["ffmpeg", "-v", "error", "-nostdin",
               "-ss", f"{first:.3f}", "-i", str(video_path),
               "-t", f"{end - first:.3f}",
               "-vf", f"fps=1/{FRAME_STEP}", "-vsync", "vfr",
               os.path.join(tmp, "%04d.png")]
        subprocess.run(cmd, capture_output=True)
        for i, name in enumerate(sorted(os.listdir(tmp))):
            frame = cv2.imread(os.path.join(tmp, name))
            if frame is None:
                continue
            if UPSCALE != 1:
                frame = cv2.resize(frame, None, fx=UPSCALE, fy=UPSCALE,
                                   interpolation=cv2.INTER_CUBIC)
            frames.append((round(first - start + i * FRAME_STEP, 1), frame))
    return frames


def clip_frames(clip):
    """Ưu tiên video gốc (nét hơn); lỗi thì dùng clip 360p đã cắt."""
    frames = read_frames(RAW_DIR / f"{clip['source_id']}.mp4", clip["start"], clip["end"])
    if not frames:
        fallback = CLIPS_DIR / f"{clip['video_id']}.mp4"
        if fallback.exists():
            print(f"  {clip['video_id']}: không đọc được video gốc, dùng clip 360p", flush=True)
            frames = read_frames(fallback, 0, clip["end"] - clip["start"])
    return frames


def ocr_clip(engine, clip):
    lines = []          # [{"text","score","first_seen","frames","_n"}]
    for t, frame in clip_frames(clip):
        result = engine.ocr(frame, cls=False)
        for page in result or []:
            for det in page or []:
                text, score = det[1][0].strip(), float(det[1][1])
                n = norm(text)
                if score < MIN_SCORE or len(n.replace(" ", "")) < MIN_CHARS:
                    continue
                for line in lines:
                    if difflib.SequenceMatcher(None, n, line["_n"]).ratio() >= DEDUP_RATIO:
                        line["frames"] += 1
                        if score > line["score"]:          # giữ bản đọc tốt nhất
                            line.update(text=text, score=round(score, 3), _n=n)
                        break
                else:
                    lines.append({"text": text, "score": round(score, 3),
                                  "first_seen": t, "frames": 1, "_n": n})
    for line in lines:
        del line["_n"]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    clips = load_json(CLIPS_JSON, [])[: args.limit]
    drafts = {} if args.overwrite else load_json(OUTPUT, {})
    todo = [c for c in clips if c["video_id"] not in drafts]
    print(f"Clip: {len(clips)} | đã có: {len(clips) - len(todo)} | cần chạy: {len(todo)}", flush=True)
    if not todo:
        return

    engine = PaddleOCR(use_angle_cls=False, lang="vi", use_gpu=not args.cpu, show_log=False)

    t0 = time.time()
    for i, clip in enumerate(todo, 1):
        lines = ocr_clip(engine, clip)
        drafts[clip["video_id"]] = {
            "ocr": "\n".join(l["text"] for l in lines),
            "ocr_lines": lines,
        }
        if i % SAVE_EVERY == 0 or i == len(todo):
            save_json(OUTPUT, drafts)
            rate = (time.time() - t0) / i
            print(f"[{i}/{len(todo)}] {rate:.1f}s/clip, còn ~{rate * (len(todo) - i) / 60:.0f} phút", flush=True)

    empty = sum(1 for c in clips if not drafts.get(c["video_id"], {}).get("ocr"))
    print(f"Xong -> {OUTPUT.name}. Clip không có chữ: {empty}/{len(clips)}")


if __name__ == "__main__":
    main()
