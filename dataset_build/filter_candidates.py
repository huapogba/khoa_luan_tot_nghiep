"""
Bước 2 - lọc danh sách video ứng viên.

Input:
    candidates.tsv  : id, channel, category, duration, title (yt-dlp flat search,
                      title có thể là bản YouTube tự dịch sang tiếng Anh)
    meta_check.tsv  : id, language, duration, live_status, WxH, upload_date, title
                      (metadata gốc, lấy bằng yt-dlp --extractor-args youtube:lang=vi)
Output:
    sources.tsv     : video giữ lại (id, channel, category, duration, upload_date, title, url)
    removed.tsv     : video bị loại + lý do

Quy tắc loại:
    1. unavailable  : không lấy được metadata (video đã xoá, playlist, giới hạn tuổi)
    2. vertical     : video dọc / Shorts (khác định dạng 16:9 của bản tin)
    3. duplicate    : trùng id
    4. MANUAL_DROP  : duyệt tay theo tiêu đề - talkshow/podcast/phỏng vấn trong
                      studio, giải thích bằng đồ hoạ, quảng cáo (PR), tin trùng sự kiện
"""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent

# id -> lý do (duyệt tay theo tiêu đề tiếng Việt gốc)
MANUAL_DROP = {
    "Hai Long chia sẻ": "phỏng vấn, ít cảnh hiện trường",
    "Bão, lũ, nắng hạn đều": "talkshow phân tích",
    "Cách sống sót mùa bão lũ": "talkshow/hướng dẫn",
    "Từ 1/7/2025, hưởng 100%": "giải thích chính sách bằng đồ hoạ",
    "Podcast:": "podcast",
    "Dừng hay giữ lễ hội chọi trâu": "talkshow tranh luận",
    "XÁC ĐỊNH CÁC NGUYÊN NHÂN GÂY TAI NẠN": "toạ đàm",
    "TẬP ĐOÀN NAM LONG": "quảng cáo doanh nghiệp",
    "QUẢN LÝ VĂN HÓA, LỄ HỘI": "toạ đàm",
    "LỄ HỘI HẢO VINH DANH": "quảng cáo doanh nghiệp",
    "NÓNG: Mùa hè 2026 có thể khắc nghiệt": "chuyên gia dự báo, dẫn trong studio",
    "Nắng nóng đầu mùa 2026 cực": "chuyên gia dự báo, dẫn trong studio",
    "bỏ ngay những vật này ra khỏi xe": "mẹo/khuyến cáo",
    "Diễn biến mới bất ngờ vụ bệnh viện K": "tổng hợp, người dẫn đọc",
    "Giá vàng cao nhất trong lịch sử, các chuyên gia": "phỏng vấn chuyên gia",
    "Toàn cảnh lời khai": "trùng sự kiện 'Hiệp đen'",
    "Vì sao số vụ tai nạn giao thông": "giải thích/phân tích",
    "Vì sao mưa lũ năm 2025": "giải thích/phân tích",
    "Nguyên nhân xảy ra mưa lũ lịch sử": "giải thích/phân tích",
    "Đại biểu Quốc hội Nguyễn Lân Hiếu": "phỏng vấn",
    "Huỳnh Như chưa tính chuyện": "phỏng vấn",
    "5 năm tới, giá vàng": "phân tích chuyên gia",
    "Từ 1/7, khám trái tuyến": "giải thích chính sách",
    "Tưng bừng lễ hội ngày đầu năm": "chuyên mục Cư dân mạng (ảnh chụp MXH)",
    "Cư Dân Mạng Ủng Hộ": "chuyên mục Cư dân mạng (ảnh chụp MXH)",
    "CDCBC": "toạ đàm",
}


def read_tsv(path):
    with path.open(encoding="utf-8-sig") as f:
        return [line.rstrip("\n").split("\t") for line in f if line.strip()]


def main():
    candidates = read_tsv(HERE / "candidates.tsv")
    meta = {row[0]: row for row in read_tsv(HERE / "meta_check.tsv")}

    kept, removed, seen = [], [], set()

    for vid, channel, category, _dur, flat_title in candidates:
        m = meta.get(vid)
        title = m[6] if m else flat_title
        reason = None

        if vid in seen:
            reason = "duplicate"
        elif m is None:
            reason = "unavailable (xoá/playlist/giới hạn tuổi)"
        else:
            w, _, h = m[4].partition("x")
            if w.isdigit() and h.isdigit() and int(h) > int(w):
                reason = "vertical/Shorts"
            else:
                for key, why in MANUAL_DROP.items():
                    if key in title:
                        reason = why
                        break

        seen.add(vid)
        if reason:
            removed.append([vid, channel, category, title, reason])
        else:
            kept.append([vid, channel, category, m[2], m[5], title,
                         f"https://www.youtube.com/watch?v={vid}"])

    with (HERE / "sources.tsv").open("w", encoding="utf-8", newline="") as f:
        csv.writer(f, delimiter="\t").writerows(kept)
    with (HERE / "removed.tsv").open("w", encoding="utf-8", newline="") as f:
        csv.writer(f, delimiter="\t").writerows(removed)

    print(f"Giữ {len(kept)} / {len(candidates)}, loại {len(removed)}")
    from collections import Counter
    print("Theo lý do :", Counter(r[4] if r[4] in ("vertical/Shorts", "duplicate") or r[4].startswith("unavailable") else "duyệt tay" for r in removed))
    print("Theo chủ đề:", dict(Counter(r[2] for r in kept)))
    print("Theo kênh  :", dict(Counter(r[1] for r in kept)))
    print("Tổng thời lượng:", round(sum(int(r[3]) for r in kept) / 3600, 1), "giờ")


if __name__ == "__main__":
    main()
