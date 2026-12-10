"""
Download URLs from urls.txt into raw/<video_id>.mp4 for cut_clips.py.

Requirements: pip install yt-dlp, and FFmpeg on PATH.

Run from the repository root:
    python -m dataset_build.preparation.down_load
    python -m dataset_build.preparation.down_load --limit 3
"""

import argparse
from pathlib import Path

import yt_dlp

from dataset_build.paths import RAW_DIR, TSV_DIR


URLS_FILE = TSV_DIR / "url1.txt"


def load_urls(path):
    with path.open(encoding="utf-8-sig") as file:
        urls = []
        seen = set()
        for line in file:
            url = line.strip()
            if url and not url.startswith("#") and url not in seen:
                urls.append(url)
                seen.add(url)
    return urls


def main():
    parser = argparse.ArgumentParser(
        description="Download videos listed in preparation/tsv/urls.txt into raw/."
    )
    parser.add_argument("--urls", type=Path, default=URLS_FILE)
    parser.add_argument("--output", type=Path, default=RAW_DIR)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if not args.urls.is_file():
        raise FileNotFoundError(f"URL list not found: {args.urls}")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be greater than 0")

    urls = load_urls(args.urls)
    if args.limit is not None:
        urls = urls[:args.limit]
    if not urls:
        raise ValueError(f"No URLs found in {args.urls}")

    args.output.mkdir(parents=True, exist_ok=True)
    options = {
        "outtmpl": str(args.output / "%(id)s.%(ext)s"),
        "format": "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/best",
        "merge_output_format": "mp4",
        "postprocessors": [
            {"key": "FFmpegVideoRemuxer", "preferedformat": "mp4"},
        ],
        "noplaylist": True,
        "overwrites": False,
        "retries": 3,
        "fragment_retries": 3,
        "socket_timeout": 30,
    }

    downloaded = 0
    skipped = 0
    failed = 0
    with yt_dlp.YoutubeDL(options) as ydl:
        for index, url in enumerate(urls, start=1):
            try:
                info = ydl.extract_info(url, download=False)
            except yt_dlp.utils.DownloadError as error:
                print(f"[{index}/{len(urls)}] FAILED: {url}\n  {error}")
                failed += 1
                continue

            video_id = info.get("id") if info else None
            if not video_id:
                print(f"[{index}/{len(urls)}] FAILED: no video ID for {url}")
                failed += 1
                continue

            target = args.output / f"{video_id}.mp4"
            if target.is_file() and target.stat().st_size > 0:
                print(f"[{index}/{len(urls)}] SKIP: {target.name} already exists")
                skipped += 1
                continue

            try:
                ydl.process_ie_result(info, download=True)
            except yt_dlp.utils.DownloadError as error:
                print(f"[{index}/{len(urls)}] FAILED: {url}\n  {error}")
                failed += 1
                continue

            if target.is_file() and target.stat().st_size > 0:
                print(f"[{index}/{len(urls)}] DOWNLOADED: {target.name}")
                downloaded += 1
            else:
                print(f"[{index}/{len(urls)}] FAILED: expected output not found: {target}")
                failed += 1

    print(
        f"Done: {downloaded} downloaded, {skipped} skipped, "
        f"{failed} failed (out of {len(urls)})."
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
