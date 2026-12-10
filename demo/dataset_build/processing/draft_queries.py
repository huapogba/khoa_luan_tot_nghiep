r"""
Bước 7a - LLM (đọc được ảnh) sinh NHÁP truy vấn cho từng clip; người duyệt lại ở bước 7b.

Input : drafts.json (bước 6), clips/<video_id>.mp4
Output: drafts_queries.json
    { "<video_id>": {
        "queries": [{"text": "...", "source": "visual|speech|ocr", "evidence": "..."}],
        "model": "...", "frames": [giây lấy frame] } }

Mỗi clip gửi cho LLM: tiêu đề video gốc, chủ đề, ASR (kèm thời gian), OCR (đã lọc rác,
có thể sai dấu) và N_FRAMES frame rải đều trong clip.

Model TỰ HOST bằng transformers (mặc định Qwen3-VL-2B-Instruct, bf16 ~4.5GB, vừa GPU 6GB;
lần đầu tự tải về ~/.cache/huggingface):
    python -m dataset_build.processing.draft_queries --local --limit 5
    python -m dataset_build.processing.draft_queries --local
    python -m dataset_build.processing.draft_queries --local --model OpenGVLab/InternVL3-2B-hf

Hoặc mọi API tương thích OpenAI (thư viện `openai` đã cài):
    # OpenAI
    $env:OPENAI_API_KEY="sk-..."
    python -m dataset_build.processing.draft_queries --model gpt-4o-mini --limit 5

    # Gemini (endpoint tương thích OpenAI)
    $env:GEMINI_API_KEY="..."
    python -m dataset_build.processing.draft_queries --api-key-env GEMINI_API_KEY `
        --base-url https://generativelanguage.googleapis.com/v1beta/openai/ --model gemini-2.5-flash --limit 5

    # Model local qua Ollama (vừa GPU 6GB), không cần key
    ollama pull qwen2.5vl:3b
    python -m dataset_build.processing.draft_queries --base-url http://localhost:11434/v1 --model qwen2.5vl:3b --limit 5

    # Chỉ in prompt của 1 clip, không gọi API
    python -m dataset_build.processing.draft_queries --model x --dry-run

Chạy lại được: clip đã có sẽ bỏ qua (--overwrite để làm lại). Lưu sau mỗi SAVE_EVERY clip.
"""

import argparse
import base64
import json
import os
import re
import time
from pathlib import Path

import cv2

from dataset_build.paths import CLIPS_DIR, EVALUATION_DIR, JSON_DIR


DRAFTS_JSON = JSON_DIR / "drafts.json"
OUTPUT = EVALUATION_DIR / "drafts_queries.json"

N_FRAMES = 4          # số frame gửi cho LLM mỗi clip
FRAME_WIDTH = 640     # thu nhỏ frame trước khi gửi (đỡ token)
JPEG_QUALITY = 80
N_QUERIES = 2
SOURCES = ("visual", "speech", "ocr")
SAVE_EVERY = 5
MAX_RETRIES = 3
LOCAL_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
MAX_NEW_TOKENS = 700

SYSTEM_PROMPT = f"""Bạn là người gán nhãn dữ liệu cho bài toán TÌM KIẾM VIDEO BẰNG VĂN BẢN tiếng Việt.
Mỗi lần bạn nhận một đoạn clip tin tức ~20 giây (cắt từ một video dài hơn) gồm: tiêu đề video gốc,
chủ đề, lời nói nhận dạng tự động (ASR), chữ trên màn hình nhận dạng tự động (OCR) và vài frame.

Hãy viết {N_QUERIES} truy vấn mà một người dùng có thể gõ để tìm ĐÚNG clip này.

Mỗi truy vấn gắn MỘT nhãn nguồn:
- "visual": chỉ dựa vào những gì NHÌN THẤY trong các frame (người, vật, hành động, bối cảnh, màu sắc).
- "speech": cần thông tin chỉ có trong lời nói (ASR), không thấy được trong hình.
- "ocr": cần thông tin chỉ có trong chữ trên màn hình (OCR), vd. địa danh, con số, tên người.

Quy tắc:
1. Ít nhất 2 truy vấn "visual". Chỉ viết "speech"/"ocr" khi ASR/OCR có thông tin cụ thể, đáng tin;
   nếu không có thì viết thêm truy vấn "visual".
2. Cụ thể, phân biệt được clip này với các clip tin tức khác cùng chủ đề. Tránh câu chung chung
   như "tai nạn giao thông", "bản tin thời tiết".
3. Tiếng Việt CÓ DẤU đầy đủ, tự nhiên, 6-20 từ. Không nhắc tới "video", "clip", "đoạn phim",
   tên kênh/báo, logo.
4. KHÔNG bịa. Mọi chi tiết phải có trong frame, ASR hoặc OCR. Tiêu đề là của CẢ video gốc, chỉ dùng
   để hiểu bối cảnh; chi tiết chỉ có trong tiêu đề mà clip không thể hiện thì không đưa vào.
5. ASR có thể sai chính tả; OCR thường mất/sai dấu tiếng Việt (vd. "Ngui dän cho biét" = "Người dân
   cho biết") - hãy sửa lại cho đúng khi dùng. Không chép nguyên văn cả câu ASR; diễn đạt lại.
6. "evidence": ghi ngắn gọn căn cứ (vd. "frame 2: xe cứu hỏa", "ASR 3.5s: ...", "OCR: P. Cổ Nhuế").

Chỉ trả về JSON, không giải thích thêm:
{{"queries": [{{"text": "...", "source": "visual", "evidence": "..."}}]}}"""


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


def grab_frames(video_path, n):
    """n frame rải đều (bỏ 2 đầu) -> [(giây, jpeg base64)]"""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in range(n):
        idx = int(total * (i + 0.5) / n)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        if w > FRAME_WIDTH:
            frame = cv2.resize(frame, (FRAME_WIDTH, int(h * FRAME_WIDTH / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok:
            out.append((round(idx / fps, 1), base64.b64encode(buf.tobytes()).decode()))
    cap.release()
    return out


def build_text(clip, frame_times):
    asr = "\n".join(f"[{s['start']:.1f}s] {s['text']}" for s in clip.get("asr_segments", [])) or "(không có lời nói)"
    ocr = "\n".join(l["text"] for l in clip.get("ocr_lines", [])) or "(không có chữ)"
    frames = ", ".join(f"frame {i + 1} = {t}s" for i, t in enumerate(frame_times))
    return (f"Tiêu đề video gốc: {clip['title']}\n"
            f"Chủ đề: {clip['category']}\n"
            f"Clip: giây {clip['start']}-{clip['end']} của video gốc\n\n"
            f"ASR:\n{asr}\n\n"
            f"OCR (có thể sai dấu):\n{ocr}\n\n"
            f"Các frame đính kèm theo thứ tự: {frames}")


def build_messages(clip, frames):
    content = [{"type": "text", "text": build_text(clip, [t for t, _ in frames])}]
    for _, b64 in frames:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]


def parse_queries(raw):
    m = re.search(r"\{.*\}", raw, re.S)
    data = json.loads(m.group(0) if m else raw)
    out = []
    for q in data.get("queries", []):
        text = str(q.get("text", "")).strip()
        source = str(q.get("source", "")).strip().lower()
        if text and source in SOURCES:
            out.append({"text": text, "source": source, "evidence": str(q.get("evidence", "")).strip()})
    if not out:
        raise ValueError("không có truy vấn hợp lệ")
    return out


class ApiLLM:
    """API tương thích OpenAI (OpenAI, Gemini, Ollama, LM Studio, vLLM...)."""

    def __init__(self, model, base_url, api_key_env, temperature):
        from openai import OpenAI
        key = os.environ.get(api_key_env) or ("local" if base_url else None)
        if not key:
            raise SystemExit(f"Chưa đặt biến môi trường {api_key_env}.")
        self.client = OpenAI(api_key=key, base_url=base_url)
        self.model, self.temperature = model, temperature

    def ask(self, messages):
        kwargs = dict(model=self.model, messages=messages, temperature=self.temperature)
        try:
            resp = self.client.chat.completions.create(response_format={"type": "json_object"}, **kwargs)
        except Exception as e:                   # server không hỗ trợ response_format
            if "response_format" not in str(e):
                raise
            resp = self.client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""


class LocalLLM:
    """Model ảnh+chữ tự host bằng transformers (AutoModelForImageTextToText)."""

    def __init__(self, model, temperature):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        print(f"Đang nạp {model} ({'GPU' if torch.cuda.is_available() else 'CPU'})...", flush=True)
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model, dtype=dtype, device_map="cuda" if torch.cuda.is_available() else "cpu").eval()
        self.temperature = temperature

    @staticmethod
    def _convert(messages):
        """Định dạng OpenAI (ảnh base64) -> định dạng chat template của transformers (ảnh PIL)."""
        import io
        from PIL import Image
        out = []
        for m in messages:
            if isinstance(m["content"], str):
                out.append({"role": m["role"], "content": [{"type": "text", "text": m["content"]}]})
                continue
            parts = []
            for p in m["content"]:
                if p["type"] == "text":
                    parts.append(p)
                else:
                    b64 = p["image_url"]["url"].split(",", 1)[1]
                    img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
                    parts.append({"type": "image", "image": img})
            # ảnh trước, chữ sau: model nhỏ làm theo hướng dẫn tốt hơn
            parts.sort(key=lambda p: p["type"] != "image")
            out.append({"role": m["role"], "content": parts})
        return out

    def ask(self, messages):
        inputs = self.processor.apply_chat_template(
            self._convert(messages), tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to(self.model.device)
        gen = dict(max_new_tokens=MAX_NEW_TOKENS)
        if self.temperature > 0:
            gen.update(do_sample=True, temperature=self.temperature, top_p=0.9)
        else:
            gen.update(do_sample=False)
        with self.torch.inference_mode():
            ids = self.model.generate(**inputs, **gen)
        new = ids[0, inputs["input_ids"].shape[1]:]
        return self.processor.decode(new, skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true", help=f"tự host bằng transformers (mặc định {LOCAL_MODEL})")
    ap.add_argument("--model", default=None, help="tên model API, hoặc id HuggingFace khi --local")
    ap.add_argument("--base-url", default=None, help="bỏ trống = OpenAI")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--frames", type=int, default=N_FRAMES)
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="in prompt của clip đầu tiên rồi thoát")
    args = ap.parse_args()

    clips = load_json(DRAFTS_JSON, [])
    if not clips:
        raise SystemExit("Chưa có drafts.json - chạy merge_drafts.py trước.")
    clips = clips[: args.limit]
    if args.local and not args.model:
        args.model = LOCAL_MODEL
    if not args.model and not args.dry_run:
        raise SystemExit("Cần --local hoặc --model <tên model API>.")

    if args.dry_run:
        frames = grab_frames(CLIPS_DIR / clips[0]["video"], args.frames)
        print(SYSTEM_PROMPT, "\n" + "-" * 60)
        print(build_text(clips[0], [t for t, _ in frames]))
        print("-" * 60, f"\n{len(frames)} frame, ~{sum(len(b) for _, b in frames) // 1024} KB base64")
        return

    out = {} if args.overwrite else load_json(OUTPUT, {})
    todo = [c for c in clips if c["video_id"] not in out]
    print(f"Clip: {len(clips)} | đã có: {len(clips) - len(todo)} | cần chạy: {len(todo)} | model: {args.model}", flush=True)
    if not todo:
        return
    llm = (LocalLLM(args.model, args.temperature) if args.local
           else ApiLLM(args.model, args.base_url, args.api_key_env, args.temperature))

    t0, failed = time.time(), []
    for i, clip in enumerate(todo, 1):
        frames = grab_frames(CLIPS_DIR / clip["video"], args.frames)
        messages = build_messages(clip, frames)
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                queries = parse_queries(llm.ask(messages))
                out[clip["video_id"]] = {"queries": queries, "model": args.model,
                                         "frames": [t for t, _ in frames]}
                break
            except Exception as e:
                print(f"  {clip['video_id']} lần {attempt}: {type(e).__name__}: {str(e)[:150]}", flush=True)
                time.sleep(2 * attempt)
        else:
            failed.append(clip["video_id"])

        if i % SAVE_EVERY == 0 or i == len(todo):
            save_json(OUTPUT, out)
            rate = (time.time() - t0) / i
            print(f"[{i}/{len(todo)}] {rate:.1f}s/clip, còn ~{rate * (len(todo) - i) / 60:.0f} phút", flush=True)

    n_q = sum(len(v["queries"]) for v in out.values())
    by_src = {s: sum(q["source"] == s for v in out.values() for q in v["queries"]) for s in SOURCES}
    print(f"Xong -> {OUTPUT.name}: {len(out)} clip, {n_q} truy vấn {by_src}")
    if failed:
        print(f"Lỗi {len(failed)} clip (chạy lại lệnh để thử lại): {failed[:10]}")


if __name__ == "__main__":
    main()
