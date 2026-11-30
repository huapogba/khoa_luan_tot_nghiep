r"""
Bước 5a - nháp ASR (lời nói) cho từng clip bằng faster-whisper, tiếng Việt.

Chạy trong môi trường Python chính (có faster-whisper + GPU), KHÔNG cần Docker.

Input : clips.json, clips/<video_id>.mp4
Output: drafts_asr.json
    { "<video_id>": {
        "asr": "toàn bộ lời nói, mỗi câu một dòng",
        "asr_segments": [{"text", "start", "end", "score"}],   # thời gian tính trong clip (0-20s)
        "model": "large-v3" } }

- VAD bỏ đoạn im lặng / chỉ có nhạc.
- Lọc câu "ảo giác" quen thuộc của Whisper tiếng Việt (vd. "Hãy subscribe cho kênh
  Ghiền Mì Gõ...") và câu có no_speech_prob cao + độ tin cậy thấp.
- Chạy lại được: clip đã có trong drafts_asr.json sẽ bỏ qua (--overwrite để làm lại).
- Lưu file sau mỗi SAVE_EVERY clip, dừng giữa chừng không mất kết quả.

Ví dụ (PowerShell, ở thư mục `do an`):
    python dataset_build\draft_asr.py --limit 5
    python dataset_build\draft_asr.py
    python dataset_build\draft_asr.py --model large-v3-turbo        # nhanh hơn
    python dataset_build\draft_asr.py --compute-type int8_float16   # nếu thiếu VRAM
"""

import argparse
import json
import math
import re
import time
from pathlib import Path

from faster_whisper import WhisperModel, decode_audio

HERE = Path(__file__).resolve().parent
CLIPS_JSON = HERE / "clips.json"
CLIPS_DIR = HERE / "clips"
OUTPUT = HERE / "drafts_asr.json"

SAMPLE_RATE = 16000
SAVE_EVERY = 10

# Câu Whisper hay "bịa" ra khi gặp nhạc nền / im lặng (tiếng Việt).
HALLUCINATION = re.compile(
    r"(ghiền mì gõ|subscribe|đăng ký kênh|like và share|bấm chuông|"
    r"cảm ơn các bạn đã (theo dõi|xem)|hẹn gặp lại các bạn|"
    r"video hấp dẫn|la la school|thank you for watching)",
    re.IGNORECASE,
)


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


def transcribe(model, clip_path, beam_size):
    try:
        audio = decode_audio(str(clip_path), sampling_rate=SAMPLE_RATE)
    except Exception:
        return []
    if audio is None or len(audio) == 0:
        return []

    segments, _ = model.transcribe(
        audio,
        language="vi",
        beam_size=beam_size,
        vad_filter=True,
        condition_on_previous_text=False,
    )

    out = []
    for seg in segments:
        text = seg.text.strip()
        if not text or HALLUCINATION.search(text):
            continue
        if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
            continue
        out.append({
            "text": text,
            "start": round(float(seg.start), 2),
            "end": round(float(seg.end), 2),
            "score": round(max(0.0, min(1.0, math.exp(float(seg.avg_logprob)))), 3),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    clips = load_json(CLIPS_JSON, [])[: args.limit]
    drafts = {} if args.overwrite else load_json(OUTPUT, {})
    todo = [c for c in clips if c["video_id"] not in drafts]
    print(f"Clip: {len(clips)} | đã có: {len(clips) - len(todo)} | cần chạy: {len(todo)}")
    if not todo:
        return

    print(f"Tải Whisper {args.model} ({args.device}, {args.compute_type})...", flush=True)
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)

    t0 = time.time()
    for i, clip in enumerate(todo, 1):
        segs = transcribe(model, CLIPS_DIR / clip["video"], args.beam_size)
        drafts[clip["video_id"]] = {
            "asr": "\n".join(s["text"] for s in segs),
            "asr_segments": segs,
            "model": args.model,
        }
        if i % SAVE_EVERY == 0 or i == len(todo):
            save_json(OUTPUT, drafts)
            rate = (time.time() - t0) / i
            print(f"[{i}/{len(todo)}] {rate:.1f}s/clip, còn ~{rate * (len(todo) - i) / 60:.0f} phút", flush=True)

    empty = sum(1 for c in clips if not drafts.get(c["video_id"], {}).get("asr"))
    print(f"Xong -> {OUTPUT.name}. Clip không có lời nói: {empty}/{len(clips)}")


if __name__ == "__main__":
    main()
