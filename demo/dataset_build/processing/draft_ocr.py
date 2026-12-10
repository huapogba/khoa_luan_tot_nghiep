"""
Generate Vietnamese OCR drafts from source-video frames with EasyOCR.

Requires EasyOCR to be installed in the active environment.

Run from the repository root with EasyOCR and OpenCV installed:
    python -m dataset_build.processing.draft_ocr --limit 5
    python -m dataset_build.processing.draft_ocr
"""

import argparse
import difflib
import json
import re
import time
import unicodedata
from pathlib import Path

import cv2
import easyocr

from dataset_build.paths import CLIPS_DIR, CLIPS_JSON, JSON_DIR, RAW_DIR


OUTPUT = JSON_DIR / "drafts_ocr.json"
FRAME_STEP = 2.0
UPSCALE = 2.0
MIN_SCORE = 0.35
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

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        return []

    frames = []
    try:
        timestamp = first
        while timestamp < end:
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            ok, frame = capture.read()
            if ok and frame is not None:
                if UPSCALE != 1:
                    frame = cv2.resize(
                        frame, None, fx=UPSCALE, fy=UPSCALE,
                        interpolation=cv2.INTER_CUBIC,
                    )
                frames.append((round(timestamp - start, 1), frame))
            timestamp += FRAME_STEP
    finally:
        capture.release()
    return frames


def clip_frames(clip):
    duration = clip["end"] - clip["start"]
    clip_path = CLIPS_DIR / clip.get("video", f"{clip['video_id']}.mp4")
    frames = read_frames(clip_path, 0, duration)
    if frames:
        return frames

    source_path = RAW_DIR / f"{clip['source_id']}.mp4"
    if source_path.exists():
        print(
            f"  {clip['video_id']}: không đọc được clip, thử video nguồn",
            flush=True,
        )
        frames = read_frames(source_path, clip["start"], clip["end"])
    if not frames:
        print(f"  {clip['video_id']}: không trích xuất được frame", flush=True)
    return frames


def ocr_clip(engine, clip):
    lines = []
    frames = clip_frames(clip)
    if not frames:
        return lines
    for timestamp, frame in frames:
        result = engine.readtext(
            frame,
            detail=1,
            paragraph=False,
            text_threshold=0.5,
            low_text=0.3,
            link_threshold=0.3,
            contrast_ths=0.05,
            adjust_contrast=0.7,
        )
        for _, recognized_text, confidence in result or []:
            text, score = recognized_text.strip(), float(confidence)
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
    if not lines:
        print(
            f"  {clip['video_id']}: không nhận dạng được chữ trong {len(frames)} frame",
            flush=True,
        )
    for line in lines:
        del line["_n"]
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    clips = load_json(CLIPS_JSON, [])[:args.limit]
    drafts = {} if args.overwrite else load_json(args.output, {})
    todo = [
        clip for clip in clips
        if not drafts.get(clip["video_id"], {}).get("ocr", "").strip()
    ]
    print(
        f"Clip: {len(clips)} | đã có: {len(clips) - len(todo)} "
        f"| cần chạy: {len(todo)}",
        flush=True,
    )
    if not todo:
        return

    engine = easyocr.Reader(["vi"], gpu=not args.cpu)

    start_time = time.time()
    for index, clip in enumerate(todo, 1):
        lines = ocr_clip(engine, clip)
        drafts[clip["video_id"]] = {
            "ocr": "\n".join(line["text"] for line in lines),
            "ocr_lines": lines,
        }
        if index % SAVE_EVERY == 0 or index == len(todo):
            save_json(args.output, drafts)
            rate = (time.time() - start_time) / index
            remaining = rate * (len(todo) - index) / 60
            print(
                f"[{index}/{len(todo)}] {rate:.1f}s/clip, còn ~{remaining:.0f} phút",
                flush=True,
            )

    empty = sum(1 for clip in clips if not drafts.get(clip["video_id"], {}).get("ocr"))
    print(f"Xong -> {args.output.name}. Clip không có chữ: {empty}/{len(clips)}")


if __name__ == "__main__":
    main()
