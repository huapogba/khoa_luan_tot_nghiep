"""
Download all videos in multivent_base.csv into the video folder.

Usage:
  python prepare/download_videos.py
  python prepare/download_videos.py --limit 20
  python prepare/download_videos.py --cookies-from-browser chrome

The script resumes incomplete downloads, skips IDs that already have a video
file, and writes failed downloads to prepare/download_failures.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse


COMPLETE_EXTENSIONS = {".mp4", ".mkv", ".webm", ".avi", ".mov"}
DEFAULT_FORMAT = "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b"


def load_video_rows(dataset: Path) -> list[dict[str, str]]:
    if dataset.suffix.lower() == ".json":
        with dataset.open("r", encoding="utf-8") as file:
            rows = json.load(file)
    else:
        with dataset.open("r", encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))

    normalized: list[dict[str, str]] = []
    for row in rows:
        video_id = str(row.get("video_id", "") or "").strip()
        url = str(row.get("video_URL", "") or "").strip()
        if not video_id and url:
            parsed = urlparse(url)
            video_id = parse_qs(parsed.query).get("v", [""])[0]
            if not video_id and parsed.netloc.lower() in {"youtu.be", "www.youtu.be"}:
                video_id = parsed.path.strip("/").split("/")[0]
            if not video_id:
                parts = [part for part in parsed.path.split("/") if part]
                video_id = parts[-1] if parts else ""
        if video_id and url:
            normalized.append({"video_id": video_id, "video_URL": url})
    return normalized


def discover_downloaded_ids(output_dir: Path) -> set[str]:
    downloaded: set[str] = set()
    if not output_dir.exists():
        return downloaded

    for path in output_dir.iterdir():
        if not path.is_file():
            continue
        if path.suffix.lower() not in COMPLETE_EXTENSIONS:
            continue

        video_id = path.name
        for suffix in (".mp4", ".mkv", ".webm", ".avi", ".mov"):
            if video_id.lower().endswith(suffix):
                video_id = video_id[: -len(suffix)]
                break

        # yt-dlp appends format names such as .f136 to separate media files.
        if ".f" in video_id:
            prefix, suffix = video_id.rsplit(".f", 1)
            if suffix.isdigit():
                continue
        downloaded.add(video_id)
    return downloaded


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download Multivent videos")
    parser.add_argument("--dataset", type=Path, default=Path("multivent_base.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("video"))
    parser.add_argument("--format", default=DEFAULT_FORMAT)
    parser.add_argument("--limit", type=int, default=0, help="Only process N IDs (0 = all)")
    parser.add_argument("--delay", type=float, default=1.0, help="Delay between downloads")
    parser.add_argument("--dry-run", action="store_true", help="List pending videos without downloading")
    parser.add_argument("--retries", type=int, default=10)
    parser.add_argument("--concurrent-fragments", type=int, default=4)
    parser.add_argument(
        "--cookies-from-browser",
        metavar="BROWSER",
        help="Optional browser cookie source, for example chrome or firefox",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    project_dir = Path(__file__).resolve().parent.parent
    dataset = args.dataset if args.dataset.is_absolute() else project_dir / args.dataset
    output_dir = args.output_dir if args.output_dir.is_absolute() else project_dir / args.output_dir

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_video_rows(dataset)

    unique_rows: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for row in rows:
        video_id = row["video_id"].strip()
        if video_id not in seen_ids:
            seen_ids.add(video_id)
            unique_rows.append(row)

    downloaded = discover_downloaded_ids(output_dir)
    pending = [row for row in unique_rows if row["video_id"].strip() not in downloaded]
    if args.limit > 0:
        pending = pending[: args.limit]

    print(f"Dataset rows: {len(rows)}")
    print(f"Unique videos: {len(unique_rows)}")
    print(f"Already downloaded: {len(downloaded)}")
    print(f"Pending in this run: {len(pending)}")

    if args.dry_run:
        for index, row in enumerate(pending, start=1):
            print(f"[{index}] {row['video_id']} {row['video_URL']}")
        return 0

    yt_dlp = shutil.which("yt-dlp")
    if yt_dlp is None:
        raise RuntimeError(
            "yt-dlp is not installed or is not in PATH. Install it with: pip install yt-dlp"
        )

    failures: list[dict[str, str]] = []
    for index, row in enumerate(pending, start=1):
        video_id = row["video_id"].strip()
        url = row["video_URL"].strip()
        print(f"\n[{index}/{len(pending)}] {video_id}")

        command = [
            yt_dlp,
            "--continue",
            "--no-overwrites",
            "--retries",
            str(args.retries),
            "--fragment-retries",
            str(args.retries),
            "--concurrent-fragments",
            str(args.concurrent_fragments),
            "--merge-output-format",
            "mp4",
            "--format",
            args.format,
            "--paths",
            str(output_dir),
            "--output",
            "%(id)s.%(ext)s",
        ]
        if args.cookies_from_browser:
            command.extend(["--cookies-from-browser", args.cookies_from_browser])
        command.append(url)

        result = subprocess.run(command, cwd=project_dir)
        if result.returncode != 0:
            failures.append({"video_id": video_id, "video_URL": url, "exit_code": str(result.returncode)})
            print(f"FAILED: {video_id}")
        else:
            print(f"DONE: {video_id}")

        if args.delay > 0 and index < len(pending):
            time.sleep(args.delay)

    failure_path = project_dir / "prepare" / "download_failures.json"
    failure_path.write_text(
        json.dumps(failures, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nDownload run complete.")
    print(f"Successful or existing: {len(unique_rows) - len(pending) + (len(pending) - len(failures))}")
    print(f"Failed: {len(failures)}")
    print(f"Failure report: {failure_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
