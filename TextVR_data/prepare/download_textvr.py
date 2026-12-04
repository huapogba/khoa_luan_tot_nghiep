"""Download and extract the official resized TextVR dataset.

Videos are organized into the project's ``Video/train`` and ``Video/test``
folders; annotations and OCR files keep their archive layout.
Usage:
    python prepare/download_textvr.py
    python prepare/download_textvr.py --output-dir path/to/TextVR_data
    python prepare/download_textvr.py --overwrite

The archive is about 5.4 GB. Install the downloader first with:
    python -m pip install gdown
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath


GOOGLE_DRIVE_FILE_ID = "1RZefU1XqODCt2NH68P0V_DMAOiQjRlSn"
TEST_ANNOTATION_URL = (
    "https://raw.githubusercontent.com/callsys/TextVR/main/"
    "data/TextVR/TextVR_test.json"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1]
ARCHIVE_NAME = "TextVR_data.zip"


def safe_member_path(destination: Path, member_name: str) -> Path:
    """Resolve a ZIP member path and reject absolute or parent-traversal paths."""
    normalized_name = member_name.replace("\\", "/")
    member = PurePosixPath(normalized_name)
    if member.is_absolute() or any(part in ("", ".", "..") for part in member.parts):
        raise ValueError(f"Unsafe path in dataset archive: {member_name}")
    if member.parts and ":" in member.parts[0]:
        raise ValueError(f"Unsafe path in dataset archive: {member_name}")

    target = destination.joinpath(*member.parts).resolve()
    if not target.is_relative_to(destination.resolve()):
        raise ValueError(f"Unsafe path in dataset archive: {member_name}")
    return target


def build_video_splits(archive: zipfile.ZipFile, members: list[zipfile.ZipInfo]) -> dict[str, str]:
    annotation = next(
        (
            info for info in members
            if PurePosixPath(info.filename.replace("\\", "/")).name.lower()
            == "textvr_train.json"
        ),
        None,
    )
    if annotation is None:
        raise ValueError("TextVR_train.json is missing from the dataset archive.")

    entries = json.loads(archive.read(annotation).decode("utf-8-sig"))
    splits: dict[str, str] = {}
    source_paths: dict[str, str] = {}
    for entry in entries:
        path = entry.get("path")
        split = entry.get("videos_info", {}).get("split")
        if not path or split not in {"train", "test"}:
            continue
        normalized_path = path.replace("\\", "/")
        filename = PurePosixPath(normalized_path).name
        previous_split = splits.get(filename)
        previous_path = source_paths.get(filename)
        if previous_path and (previous_path != normalized_path or previous_split != split):
            raise ValueError(f"Video filenames are not unique in the annotations: {filename}")
        splits[filename] = split
        source_paths[filename] = normalized_path
    return splits


def extract_archive(archive_path: Path, destination: Path, overwrite: bool) -> tuple[int, int]:
    extracted = 0
    skipped = 0
    destination.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        for info in members:
            safe_member_path(destination, info.filename)
        video_splits = build_video_splits(archive, members)

        # Official downloads may include one enclosing TextVR_data directory.
        files = [info for info in members if not info.is_dir()]
        top_levels = {
            PurePosixPath(info.filename.replace("\\", "/")).parts[0]
            for info in files
            if PurePosixPath(info.filename.replace("\\", "/")).parts
        }
        strip_dataset_root = top_levels == {"TextVR_data"}

        for info in members:
            parts = PurePosixPath(info.filename.replace("\\", "/")).parts
            if strip_dataset_root:
                parts = parts[1:]
            if not parts:
                continue

            if info.is_dir() and parts[0].lower() in {"video", "videos"}:
                continue
            if len(parts) >= 3 and parts[0].lower() in {"video", "videos"}:
                filename = parts[-1]
                split = video_splits.get(filename)
                if not split:
                    raise ValueError(f"No train/test split found for video: {info.filename}")
                parts = ("Video", split, filename)

            target = destination.joinpath(*parts)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and not overwrite:
                skipped += 1
                continue

            temporary_path = target.with_name(target.name + ".download-part")
            try:
                with archive.open(info) as source, temporary_path.open("wb") as output:
                    shutil.copyfileobj(source, output)
                temporary_path.replace(target)
            finally:
                if temporary_path.exists():
                    temporary_path.unlink()
            extracted += 1

    return extracted, skipped


def download_test_annotation(destination: Path, overwrite: bool) -> bool:
    target = destination / "TextVR_test.json"
    if target.exists() and not overwrite:
        return False

    temporary_path = target.with_name(target.name + ".download-part")
    request = urllib.request.Request(
        TEST_ANNOTATION_URL,
        headers={"User-Agent": "TextVR-dataset-downloader"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            with temporary_path.open("wb") as output:
                shutil.copyfileobj(response, output)
        if temporary_path.stat().st_size == 0:
            raise RuntimeError("The downloaded TextVR_test.json is empty.")
        temporary_path.replace(target)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the official TextVR dataset.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Folder to extract the dataset into (default: this TextVR_data folder).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace files that already exist in the output folder.",
    )
    args = parser.parse_args()
    destination = args.output_dir.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    archive_path = destination / ARCHIVE_NAME

    try:
        import gdown
    except ImportError:
        print(
            "Missing dependency: gdown. Install it with "
            "'python -m pip install gdown' and run this script again.",
            file=sys.stderr,
        )
        return 1

    print(f"Downloading official TextVR archive to: {archive_path}")
    downloaded_path = gdown.download(
        id=GOOGLE_DRIVE_FILE_ID,
        output=str(archive_path),
        quiet=False,
        fuzzy=True,
        resume=True,
    )
    if not downloaded_path or not archive_path.is_file():
        print("Google Drive download failed; the partial file was kept for resume.", file=sys.stderr)
        return 1

    try:
        extracted, skipped = extract_archive(archive_path, destination, args.overwrite)
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
        print(f"Could not extract the TextVR archive: {exc}", file=sys.stderr)
        print(f"The archive was kept so you can retry: {archive_path}", file=sys.stderr)
        return 1

    try:
        annotation_downloaded = download_test_annotation(destination, args.overwrite)
    except (OSError, RuntimeError, urllib.error.URLError) as exc:
        print(f"Dataset extracted, but TextVR_test.json could not be downloaded: {exc}", file=sys.stderr)
        print(f"Retry the annotation download from: {TEST_ANNOTATION_URL}", file=sys.stderr)
        return 1

    if archive_path.exists():
        archive_path.unlink()
    print(f"Extracted {extracted} files; left {skipped} existing files unchanged.")
    if annotation_downloaded:
        print("Downloaded TextVR_test.json from the official repository.")
    else:
        print("Kept the existing TextVR_test.json.")
    print(f"Dataset location: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
