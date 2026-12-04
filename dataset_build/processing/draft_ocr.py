"""
Generate OCR drafts from source-video frames with PaddleOCR.

Run from the repository root in the OCR Docker image:
    python -m dataset_build.processing.draft_ocr --limit 5
    python -m dataset_build.processing.draft_ocr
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

import cv2
from paddleocr import PaddleOCR

from dataset_build.paths import CLIPS_DIR, CLIPS_JSON, JSON_DIR, RAW_DIR


OUTPUT = JSON_DIR / "drafts_ocr.json"
FRAME_STEP = 2.0
UPSCALE = 2.0
MIN_SCORE = 0.6
MIN_CHARS = 2
DEDUP_RATIO = 0.85
SAVE_EVERY = 10


def load_json(path, default):
    if path.exists():
        with path.open(encoding="utf-8") as file:
            return json.load(file)
    return default


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".tmp")
    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=1)
    temp_path.replace(path)


def norm(text):
    text = unicodedata.normalize("NFC", text).casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def read_frames(video_path, start, end):
    first = start + FRAME_STEP / 2
    if first >= end:
        return []

    frames = []
    with tempfile.TemporaryDirectory() as temp_dir:
        cmd = [
            "ffmpeg", "-v", "error", "-nostdin",
            "-ss", f"{first:.3f}", "-i", str(video_path),
            "-t", f"{end - first:.3f}",
            "-vf", f"fps=1/{FRAME_STEP}", "-vsync", "vfr",
            os.path.join(temp_dir, "%04d.png"),
        ]
        subprocess.run(cmd, capture_output=True)
        for index, name in enumerate(sorted(os.listdir(temp_dir))):
            frame = cv2.imread(os.path.join(temp_dir, name))
            if frame is None:
                continue
            if UPSCALE != 1:
                frame = cv2.resize(
                    frame, None, fx=UPSCALE, fy=UPSCALE,
                    interpolation=cv2.INTER_CUBIC,
                )
            frames.append((round(first - start + index * FRAME_STEP, 1), frame))
    return frames


def clip_frames(clip):
    frames = read_frames(
        RAW_DIR / f"{clip['source_id']}.mp4",
        clip["start"],
        clip["end"],
    )
    if not frames:
        fallback = CLIPS_DIR / f"{clip['video_id']}.mp4"
        if fallback.exists():
            print(
                f"  {clip['video_id']}: source video unavailable, using clip file",
                flush=True,
            )
            frames = read_frames(fallback, 0, clip["end"] - clip["start"])
    return frames


def ocr_clip(engine, clip):
    lines = []
    for timestamp, frame in clip_frames(clip):
        result = engine.ocr(frame, cls=False)
        for page in result or []:
            for detection in page or []:
                text, score = detection[1][0].strip(), float(detection[1][1])
                normalized = norm(text)
                if score < MIN_SCORE or len(normalized.replace(" ", "")) < MIN_CHARS:
                    continue
                for line in lines:
                    if difflib.SequenceMatcher(
                        None, normalized, line["_n"]
                    ).ratio() >= DEDUP_RATIO:
                        line["frames"] += 1
                        if score > line["score"]:
                            line.update(text=text, score=round(score, 3), _n=normalized)
                        break
                else:
                    lines.append({
                        "text": text,
                        "score": round(score, 3),
                        "first_seen": timestamp,
                        "frames": 1,
                        "_n": normalized,
                    })
    for line in lines:
        del line["_n"]
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    clips = load_json(CLIPS_JSON, [])[:args.limit]
    drafts = {} if args.overwrite else load_json(OUTPUT, {})
    todo = [clip for clip in clips if clip["video_id"] not in drafts]
    print(
        f"Clip: {len(clips)} | đã có: {len(clips) - len(todo)} "
        f"| cần chạy: {len(todo)}",
        flush=True,
    )
    if not todo:
        return

    engine = PaddleOCR(
        use_angle_cls=False,
        lang="vi",
        use_gpu=not args.cpu,
        show_log=False,
    )

    start_time = time.time()
    for index, clip in enumerate(todo, 1):
        lines = ocr_clip(engine, clip)
        drafts[clip["video_id"]] = {
            "ocr": "\n".join(line["text"] for line in lines),
            "ocr_lines": lines,
        }
        if index % SAVE_EVERY == 0 or index == len(todo):
            save_json(OUTPUT, drafts)
            rate = (time.time() - start_time) / index
            remaining = rate * (len(todo) - index) / 60
            print(
                f"[{index}/{len(todo)}] {rate:.1f}s/clip, còn ~{remaining:.0f} phút",
                flush=True,
            )

    empty = sum(1 for clip in clips if not drafts.get(clip["video_id"], {}).get("ocr"))
    print(f"Xong -> {OUTPUT.name}. Clip không có chữ: {empty}/{len(clips)}")


if __name__ == "__main__":
    main()
