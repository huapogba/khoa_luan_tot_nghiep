r"""
Bước 5b (bản 2) - nháp OCR tiếng Việt: PaddleOCR TÌM chữ + VietOCR ĐỌC chữ.

Model nhận dạng `lang="vi"` của PaddleOCR 2.x là model Latin chung, đọc sai dấu
("Ngui dän cho biét"). Ở đây PaddleOCR chỉ làm detection (rec=False), từng box
được cắt ra rồi đưa cho VietOCR (huấn luyện riêng cho tiếng Việt) nhận dạng.

Chạy TRONG DOCKER (image riêng có cả paddle + torch + vietocr):
    docker compose -f dataset_build\docker-compose.ocr.yml build ocr-vietocr
    docker compose -f dataset_build\docker-compose.ocr.yml run --rm ocr-vietocr python dataset_build/draft_ocr_vietocr.py --limit 20
    docker compose -f dataset_build\docker-compose.ocr.yml run --rm ocr-vietocr

Tuỳ chọn:
    --model vgg_transformer   (mặc định, chính xác hơn)  | vgg_seq2seq (nhanh hơn)
    --beamsearch              chính xác hơn chút, chậm hơn nhiều
    --output <file>           mặc định drafts_ocr_vietocr.json (để so với drafts_ocr.json cũ)
    --only drafts_queries_2.json   chỉ chạy các clip còn giữ (360 thay vì 488)

Output: cùng định dạng với draft_ocr.py, nên merge_drafts.py / draft_queries.py dùng được:
    { "<video_id>": { "ocr": "...", "ocr_lines": [{"text","score","first_seen","frames"}] } }
"""

import argparse
import difflib
import time
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image
from paddleocr import PaddleOCR
from vietocr.tool.config import Cfg
from vietocr.tool.predictor import Predictor

# Dùng lại phần đọc frame / tiện ích của bản cũ (frame step, upscale, fallback clip 360p).
from draft_ocr import CLIPS_JSON, clip_frames, load_json, norm, save_json

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "drafts_ocr_vietocr.json"
WEIGHTS_DIR = Path("/root/.cache/vietocr")   # mount volume để không tải lại mỗi lần

# --- detection (PaddleOCR) ---
DET_LIMIT_SIDE = 1920   # mặc định 960 sẽ thu nhỏ lại frame đã upscale -> mất chữ nhỏ
DET_BOX_THRESH = 0.5
DET_UNCLIP = 1.8        # nới box rộng hơn mặc định (1.5) để không cắt mất dấu trên/dưới
MIN_BOX_H = 16          # px (trên frame đã upscale); bỏ chữ li ti ở nền
PAD_Y = 0.15            # đệm thêm theo chiều cao box (tỉ lệ h) trước khi cắt
PAD_X = 0.05

# --- recognition (VietOCR) + lọc ---
MIN_SCORE = 0.75
MIN_CHARS = 3
ONE_SHOT_MIN_SCORE = 0.85   # dòng chỉ thấy ở 1 frame, ngắn -> cần điểm cao hơn (lọc logo/biển hiệu)
ONE_SHOT_MAX_CHARS = 8
DEDUP_RATIO = 0.85
BATCH = 32
SAVE_EVERY = 10


def build_recognizer(name, use_gpu, beamsearch):
    config = Cfg.load_config_from_name(name)
    config["device"] = "cuda:0" if use_gpu else "cpu"
    config["predictor"]["beamsearch"] = beamsearch
    config["cnn"]["pretrained"] = False
    weights = config["weights"]
    if str(weights).startswith("http"):
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        local = WEIGHTS_DIR / f"{name}.pth"
        if not local.exists():
            print(f"Tải weights VietOCR {name} ...", flush=True)
            r = requests.get(weights, timeout=600)
            r.raise_for_status()
            local.write_bytes(r.content)
        config["weights"] = str(local)
    return Predictor(config)


def crop_box(img, box):
    """Cắt box 4 điểm (có thể nghiêng) thành ảnh ngang, có đệm thêm để giữ dấu."""
    p = np.array(box, dtype=np.float32)
    w = max(np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[3]))
    h = max(np.linalg.norm(p[3] - p[0]), np.linalg.norm(p[2] - p[1]))
    if h < MIN_BOX_H or w < 1 or h > 1.5 * w:   # quá nhỏ hoặc chữ dọc -> bỏ
        return None
    u = (p[1] - p[0]) / (np.linalg.norm(p[1] - p[0]) + 1e-6)
    v = (p[3] - p[0]) / (np.linalg.norm(p[3] - p[0]) + 1e-6)
    px, py = PAD_X * h, PAD_Y * h
    src = np.float32([p[0] - u * px - v * py, p[1] + u * px - v * py,
                      p[2] + u * px + v * py, p[3] - u * px + v * py])
    W, H = int(round(w + 2 * px)), int(round(h + 2 * py))
    dst = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    M = cv2.getPerspectiveTransform(src, dst)
    crop = cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


def recognize(rec, crops):
    """[(text, prob)] cho danh sách ảnh crop, chạy theo batch nếu VietOCR hỗ trợ."""
    out = []
    for i in range(0, len(crops), BATCH):
        chunk = crops[i:i + BATCH]
        try:
            texts, probs = rec.predict_batch(chunk, return_prob=True)
        except (AttributeError, TypeError):
            texts, probs = zip(*(rec.predict(c, return_prob=True) for c in chunk))
        out.extend((t, float(s)) for t, s in zip(texts, probs))
    return out


def detect(det, frame):
    # Gọi thẳng text_detector: paddleocr 2.7.3 có bug ở ocr(rec=False)
    # ("if not dt_boxes" trên numpy array -> ValueError).
    out = det.text_detector(frame)
    dt_boxes = out[0] if isinstance(out, tuple) else out
    if dt_boxes is None or len(dt_boxes) == 0:
        return []
    boxes = [b.tolist() if hasattr(b, "tolist") else b for b in dt_boxes]
    # sắp xếp trên -> dưới, trái -> phải cho dễ đọc
    return sorted(boxes, key=lambda b: (round(min(pt[1] for pt in b) / 20), min(pt[0] for pt in b)))


def ocr_clip(det, rec, clip):
    lines = []   # [{"text","score","first_seen","frames","_n"}]
    for t, frame in clip_frames(clip):
        crops = [c for c in (crop_box(frame, b) for b in detect(det, frame)) if c is not None]
        if not crops:
            continue
        seen_this_frame = set()
        for text, score in recognize(rec, crops):
            text = text.strip()
            n = norm(text)
            if score < MIN_SCORE or len(n.replace(" ", "")) < MIN_CHARS:
                continue
            for idx, line in enumerate(lines):
                if difflib.SequenceMatcher(None, n, line["_n"]).ratio() >= DEDUP_RATIO:
                    if idx not in seen_this_frame:
                        line["frames"] += 1
                        seen_this_frame.add(idx)
                    if score > line["score"]:          # giữ bản đọc tốt nhất
                        line.update(text=text, score=round(score, 3), _n=n)
                    break
            else:
                seen_this_frame.add(len(lines))
                lines.append({"text": text, "score": round(score, 3),
                              "first_seen": t, "frames": 1, "_n": n})
    kept = []
    for line in lines:
        short = len(line["_n"].replace(" ", "")) <= ONE_SHOT_MAX_CHARS
        if line["frames"] == 1 and short and line["score"] < ONE_SHOT_MIN_SCORE:
            continue
        del line["_n"]
        kept.append(line)
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--model", default="vgg_transformer", choices=["vgg_transformer", "vgg_seq2seq"])
    ap.add_argument("--beamsearch", action="store_true")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--only", type=Path, default=None,
                    help="chỉ chạy các clip có key trong file JSON này (vd drafts_queries_2.json)")
    args = ap.parse_args()

    clips = load_json(CLIPS_JSON, [])
    if args.only:
        keep = set(load_json(HERE / args.only.name if not args.only.exists() else args.only, {}))
        clips = [c for c in clips if c["video_id"] in keep]
    clips = clips[: args.limit]
    drafts = {} if args.overwrite else load_json(args.output, {})
    todo = [c for c in clips if c["video_id"] not in drafts]
    print(f"Clip: {len(clips)} | đã có: {len(clips) - len(todo)} | cần chạy: {len(todo)} "
          f"| model: {args.model}{' + beam' if args.beamsearch else ''}", flush=True)
    if not todo:
        return

    det = PaddleOCR(use_angle_cls=False, lang="vi", use_gpu=not args.cpu, show_log=False,
                    det_limit_side_len=DET_LIMIT_SIDE, det_limit_type="max",
                    det_db_box_thresh=DET_BOX_THRESH, det_db_unclip_ratio=DET_UNCLIP)
    rec = build_recognizer(args.model, not args.cpu, args.beamsearch)

    t0 = time.time()
    for i, clip in enumerate(todo, 1):
        lines = ocr_clip(det, rec, clip)
        drafts[clip["video_id"]] = {
            "ocr": "\n".join(l["text"] for l in lines),
            "ocr_lines": lines,
        }
        if i % SAVE_EVERY == 0 or i == len(todo):
            save_json(args.output, drafts)
            rate = (time.time() - t0) / i
            print(f"[{i}/{len(todo)}] {rate:.1f}s/clip, còn ~{rate * (len(todo) - i) / 60:.0f} phút", flush=True)

    empty = sum(1 for c in clips if not drafts.get(c["video_id"], {}).get("ocr"))
    print(f"Xong -> {args.output.name}. Clip không có chữ: {empty}/{len(clips)}")


if __name__ == "__main__":
    main()
