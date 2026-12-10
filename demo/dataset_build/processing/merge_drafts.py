r"""
Bước 6 - gộp nháp ASR + OCR theo video_id thành một file để viết truy vấn.

Input : clips.json, drafts_asr.json, and drafts_ocr_vietocr.json by default
Output: processing/json/drafts.json, in the same order as clips.json:
    [ { "video_id", "video", "source_id", "clip_index", "channel", "category",
        "title", "url", "upload_date", "start", "end",
        "asr": "...", "asr_segments": [...],
        "ocr": "...", "ocr_lines": [...],      # đã bỏ chữ "rác" lặp lại
        "ocr_dropped": ["..."],                # các dòng OCR đã bỏ (để kiểm tra)
        "has_asr": bool, "has_ocr": bool } ]

Lọc OCR "rác" (logo kênh, đồng hồ, dòng chữ cố định của chương trình):
    - dòng xuất hiện trong clip của >= MIN_SOURCES video gốc khác nhau
    - dòng là một mảnh của tên kênh (vd. "XPRESS" của "VnExpress")
    --keep-boilerplate để giữ nguyên.

Ví dụ (PowerShell, ở thư mục `do an`):
    python -m dataset_build.processing.merge_drafts
    python -m dataset_build.processing.merge_drafts --min-sources 3
    python -m dataset_build.processing.merge_drafts --ocr-json dataset_build/processing/json/drafts_ocr.json
"""

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from dataset_build.paths import CLIPS_JSON, JSON_DIR

ASR_JSON = JSON_DIR / "drafts_asr.json"
DEFAULT_OCR_JSON = JSON_DIR / "drafts_ocr_vietocr.json"
OUTPUT = JSON_DIR / "drafts.json"

MIN_SOURCES = 5       # dòng OCR gặp ở >= ngần này video gốc -> coi là rác
MIN_LOGO_CHARS = 3    # mảnh tên kênh phải dài ít nhất ngần này ký tự


def load_json(path, default):
    if path.exists():
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    print(f"! Không thấy {path.name}, coi như rỗng")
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


def compact(text):
    return norm(text).replace(" ", "")


def find_boilerplate(clips, ocr, min_sources):
    """Tập các dòng OCR (đã chuẩn hoá) xuất hiện ở >= min_sources video gốc."""
    sources = defaultdict(set)
    for clip in clips:
        for line in ocr.get(clip["video_id"], {}).get("ocr_lines", []):
            sources[norm(line["text"])].add(clip["source_id"])
    return {n for n, s in sources.items() if len(s) >= min_sources}


def is_channel_fragment(text, channel):
    c = compact(text)
    return len(c) >= MIN_LOGO_CHARS and c in compact(channel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-sources", type=int, default=MIN_SOURCES)
    ap.add_argument("--keep-boilerplate", action="store_true")
    ap.add_argument("--ocr-json", type=Path, default=DEFAULT_OCR_JSON)
    args = ap.parse_args()

    clips = load_json(CLIPS_JSON, [])
    asr = load_json(ASR_JSON, {})
    ocr = load_json(args.ocr_json, {})

    boiler = set() if args.keep_boilerplate else find_boilerplate(clips, ocr, args.min_sources)
    dropped_count = Counter()

    merged = []
    for clip in clips:
        vid = clip["video_id"]
        a = asr.get(vid, {})
        o = ocr.get(vid, {})

        kept, dropped = [], []
        for line in o.get("ocr_lines", []):
            if not args.keep_boilerplate and (
                norm(line["text"]) in boiler or is_channel_fragment(line["text"], clip["channel"])
            ):
                dropped.append(line["text"])
                dropped_count[line["text"]] += 1
            else:
                kept.append(line)

        asr_text = a.get("asr", "").strip()
        ocr_text = "\n".join(l["text"] for l in kept)
        merged.append({
            **clip,
            "asr": asr_text,
            "asr_segments": a.get("asr_segments", []),
            "ocr": ocr_text,
            "ocr_lines": kept,
            "ocr_dropped": dropped,
            "has_asr": bool(asr_text),
            "has_ocr": bool(ocr_text),
            "_in_asr": vid in asr,
            "_in_ocr": vid in ocr,
        })

    # ---- thống kê ----
    n = len(merged)
    miss_asr = [m["video_id"] for m in merged if not m["_in_asr"]]
    miss_ocr = [m["video_id"] for m in merged if not m["_in_ocr"]]
    for m in merged:
        del m["_in_asr"], m["_in_ocr"]
    no_asr = sum(not m["has_asr"] for m in merged)
    no_ocr = sum(not m["has_ocr"] for m in merged)
    neither = sum(not m["has_asr"] and not m["has_ocr"] for m in merged)

    save_json(OUTPUT, merged)

    print(f"Clip: {n}  ->  {OUTPUT.name}")
    print(f"  chưa chạy ASR: {len(miss_asr)}   chưa chạy OCR: {len(miss_ocr)}")
    print(f"  không có lời : {no_asr} ({no_asr / max(n, 1):.0%})")
    print(f"  không có chữ : {no_ocr} ({no_ocr / max(n, 1):.0%})")
    print(f"  không có cả 2: {neither}")
    if miss_asr[:5] or miss_ocr[:5]:
        print(f"  vd. thiếu ASR: {miss_asr[:5]}  thiếu OCR: {miss_ocr[:5]}")

    print("\nTheo chủ đề (clip / có lời / có chữ):")
    by_cat = defaultdict(list)
    for m in merged:
        by_cat[m["category"]].append(m)
    for cat, items in sorted(by_cat.items()):
        print(f"  {cat:<20} {len(items):>4} {sum(i['has_asr'] for i in items):>5} "
              f"{sum(i['has_ocr'] for i in items):>5}")

    if not args.keep_boilerplate:
        total = sum(dropped_count.values())
        print(f"\nĐã bỏ {total} dòng OCR rác ({len(boiler)} dòng lặp ở >= {args.min_sources} video gốc"
              f" + mảnh tên kênh). Hay gặp nhất:")
        for text, c in dropped_count.most_common(15):
            print(f"  {c:>4}  {text}")


if __name__ == "__main__":
    main()
