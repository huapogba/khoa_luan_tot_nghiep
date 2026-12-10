"""
Bước 4 - cắt video gốc (raw/) thành clip ngắn để gán nhãn truy vấn.

Input:
    sources.tsv : id, channel, category, duration, upload_date, title, url
    raw/<id>.mp4
Output:
    clips/<id>_<start>_<end>.mp4   (đặt tên kiểu MSVD, start/end tính bằng giây)
    processing/json/clips.json     (metadata từng clip, cùng thứ tự với tên file)

Quy tắc cắt:
    - bỏ HEAD_SKIP giây đầu và TAIL_SKIP giây cuối (intro/outro, logo kênh)
    - số clip = min(MAX_CLIPS, phần còn lại // (CLIP_LEN + MIN_GAP)), tối thiểu 1
    - chia phần còn lại thành n đoạn bằng nhau, lấy clip ở giữa mỗi đoạn
      -> các clip trải đều và cách nhau ít nhất MIN_GAP giây
    - encode lại H.264 480p + AAC, +faststart (xem được trực tiếp trên trình duyệt)

Chạy lại được: clip đã có sẽ bỏ qua.

Ví dụ:
    python -m dataset_build.preparation.cut_clips --dry-run
    python -m dataset_build.preparation.cut_clips --limit 3
    python -m dataset_build.preparation.cut_clips
"""

import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dataset_build.paths import CLIPS_DIR, CLIPS_JSON, RAW_DIR, TSV_DIR


SOURCES = TSV_DIR / "sources.tsv"

CLIP_LEN = 20        # giây
MAX_CLIPS = 5        # tối đa clip / video
HEAD_SKIP = 8
TAIL_SKIP = 8
MIN_GAP = 5          # khoảng cách tối thiểu giữa 2 clip
MAX_HEIGHT = 480


def load_sources():
    with SOURCES.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f, delimiter="\t") if r]
    keys = ["source_id", "channel", "category", "duration", "upload_date", "title", "url"]
    return [dict(zip(keys, r)) for r in rows]


def probe_duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 0.0


def plan_clips(duration):
    """Trả về [(start, end)] (số nguyên giây) cho một video."""
    start_ok = HEAD_SKIP
    end_ok = duration - TAIL_SKIP
    usable = end_ok - start_ok

    if usable < CLIP_LEN:
        # video quá ngắn: lấy 1 clip ở giữa nếu đủ dài
        if duration < CLIP_LEN:
            return []
        s = int((duration - CLIP_LEN) / 2)
        return [(s, s + CLIP_LEN)]

    n = max(1, min(MAX_CLIPS, int(usable // (CLIP_LEN + MIN_GAP))))
    bin_len = usable / n
    clips = []
    for i in range(n):
        center = start_ok + bin_len * (i + 0.5)
        s = int(round(center - CLIP_LEN / 2))
        clips.append((s, s + CLIP_LEN))
    return clips


def cut(src, dst, start, length):
    tmp = dst.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", str(start), "-i", str(src), "-t", str(length),
        "-vf", f"scale=-2:'min({MAX_HEIGHT},ih)'",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k", "-ac", "2",
        "-movflags", "+faststart",
        str(tmp),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        return r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "ffmpeg failed"
    tmp.replace(dst)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="chỉ xử lý N video đầu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    sources = load_sources()[: args.limit]
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)

    records, jobs, missing = [], [], []
    for src in sources:
        raw = RAW_DIR / f"{src['source_id']}.mp4"
        if not raw.exists():
            missing.append(src["source_id"])
            continue
        duration = probe_duration(raw)
        for k, (s, e) in enumerate(plan_clips(duration)):
            clip_id = f"{src['source_id']}_{s}_{e}"
            records.append({
                "video_id": clip_id,
                "video": f"{clip_id}.mp4",
                "source_id": src["source_id"],
                "clip_index": k,
                "channel": src["channel"],
                "category": src["category"],
                "title": src["title"],
                "url": src["url"],
                "upload_date": src["upload_date"],
                "start": s,
                "end": e,
            })
            dst = CLIPS_DIR / f"{clip_id}.mp4"
            if not dst.exists():
                jobs.append((raw, dst, s, e - s))

    print(f"Video: {len(sources)} (thiếu file: {len(missing)})  |  Clip: {len(records)}  |  Cần cắt: {len(jobs)}")
    if missing:
        print("  Thiếu:", ", ".join(missing))
    if args.dry_run:
        from collections import Counter
        per_video = Counter(r["source_id"] for r in records)
        print("  Phân bố số clip/video:", dict(sorted(Counter(per_video.values()).items())))
        print("  Theo chủ đề:", dict(Counter(r["category"] for r in records)))
        return

    failed = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(cut, *job): job for job in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            err = fut.result()
            job = futures[fut]
            if err:
                failed.append((job[1].name, err))
                print(f"[{i}/{len(jobs)}] LỖI {job[1].name}: {err}", flush=True)
            elif i % 20 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] ok", flush=True)

    failed_names = {name for name, _ in failed}
    records = [r for r in records if r["video"] not in failed_names]
    CLIPS_JSON.parent.mkdir(parents=True, exist_ok=True)
    with CLIPS_JSON.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)

    print(f"Xong: {len(records)} clip -> {CLIPS_JSON.name}, lỗi: {len(failed)}")


if __name__ == "__main__":
    main()
