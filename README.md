# Truy xuất video theo văn bản kết hợp tín hiệu thị giác, OCR và ASR

Repository nghiên cứu và thực nghiệm hệ thống **text-to-video retrieval (t2v)**: nhận một truy vấn ngôn ngữ tự nhiên, tìm và xếp hạng các video phù hợp. Hệ thống kết hợp biểu diễn thị giác–ngôn ngữ với chữ xuất hiện trong video (OCR), lời nói được chuyển thành văn bản (ASR), và thử nghiệm reranking trên tập video tiếng Việt.

Repo gồm ba bộ dữ liệu đánh giá **MSVD, TextVR, MultiVENT**, một pipeline xây dựng dữ liệu tiếng Việt và ứng dụng demo tìm kiếm. README này tổng hợp phương pháp, giao thức và các kết quả đã ghi nhận; hướng dẫn xử lý chi tiết nằm trong từng thư mục.

## 1. Mục tiêu nghiên cứu

Các thí nghiệm tập trung vào ba câu hỏi:

1. Embedding thị giác–ngôn ngữ có đáp ứng được truy vấn cần đọc chữ hoặc hiểu lời nói trong video không?
2. Kết hợp OCR/ASR cải thiện retrieval như thế nào trên các tập dữ liệu có đặc điểm khác nhau?
3. Reranking các ứng viên ban đầu có cải thiện thứ hạng, và cần đánh đổi chi phí xử lý ra sao?

Các thành phần được triển khai gồm trích xuất embedding video, lập chỉ mục FAISS, OCR/ASR, lexical retrieval bằng BM25, kết hợp điểm, đánh giá retrieval và giao diện tìm kiếm. Kết quả bên dưới là **thực nghiệm trong repo**, không phải tuyên bố đạt state of the art hay tái lập đầy đủ giao thức của các bài báo gốc.

## 2. Cấu trúc repository

```text
tan/
├── MSVD_data/                   # MSVD: dữ liệu, pipeline Qwen và các baseline
│   ├── Video/                   # train / val / test
│   ├── processing/              # Video embedding, OCR, ASR và artifacts
│   ├── evaluate/                # Đánh giá Qwen + fusion
│   └── msvd_evaluate/           # CLIP, CLIP4Clip, LanguageBind, X-CLIP
├── TextVR_data/                 # Retrieval trên video có thông tin văn bản
│   ├── processing/
│   └── evaluate/
├── multivent_base_data/         # Retrieval video đa ngôn ngữ
│   ├── prepare/
│   ├── processing/
│   └── evaluate/
├── demo/
│   ├── dataset_build/           # Pipeline tập video tiếng Việt (README riêng)
│   │   ├── preparation/
│   │   ├── processing/
│   │   ├── evaluate/
│   │   ├── raw/
│   │   ├── clips/
│   │   ├── paths.py
│   │   ├── requirements.txt
│   │   └── README.md
│   ├── backend/                # Flask API tìm kiếm và phục vụ video
│   └── frontend/               # HTML, CSS, JavaScript
└── README.md
```

| Thành phần | Tài liệu chi tiết |
|---|---|
| MSVD: chuẩn bị dữ liệu, Qwen, OCR/ASR và đánh giá | [MSVD_data/README.md](MSVD_data/README.md) |
| Các baseline và fine-tuning trên MSVD | [MSVD_data/msvd_evaluate/README.md](MSVD_data/msvd_evaluate/README.md) |
| TextVR | [TextVR_data/README.md](TextVR_data/README.md) |
| MultiVENT | [multivent_base_data/README.md](multivent_base_data/README.md) |
| Xây dựng dữ liệu tiếng Việt | [demo/dataset_build/README.md](demo/dataset_build/README.md) |

Đường dẫn hiện tại của pipeline tiếng Việt là `demo/dataset_build/`. Các lệnh `python -m dataset_build...` cần chạy từ thư mục `demo/`.

## 3. Dữ liệu và giao thức đánh giá

### 3.1. Quy mô thí nghiệm

| Tập đánh giá | Video ứng viên | Truy vấn t2v | Cách lấy truy vấn | Video có OCR / ASR |
|---|---:|---:|---|---:|
| MSVD test | 670 | 27.763 | Toàn bộ caption của video test | 218 / 0 |
| TextVR test | 2.727 | 2.727 | Caption đầu tiên của mỗi video | 2.726 / 0 |
| MultiVENT khả dụng | 1.406 | 1.406 | `video_description` của mỗi video | 1.192 / 1.027 |
| Tập tiếng Việt | 430 | 1.570 | Truy vấn theo nhóm visual, OCR, speech | Theo artifacts của pipeline |

Đây là số lượng của các lần chạy được báo cáo, không đồng nghĩa với quy mô đầy đủ của dataset gốc. MultiVENT có 2.396 bản ghi metadata thuộc năm ngôn ngữ: English, Korean, Chinese, Russian và Arabic; kết quả chỉ sử dụng 1.406 video khả dụng. Tên script chứa `1K` không có nghĩa lần chạy này chỉ có 1.000 video.

MSVD có các split train/val/test lần lượt **1.200 / 100 / 670 video**, tương ứng **48.774 / 4.290 / 27.763 caption**. Các script fine-tuning dùng train và validation; kết quả trong README là test. TextVR có 10.596 bản ghi annotation train, trong khi thư mục video train hiện có 7.869 video; không nên suy ra số video tải được chỉ từ annotation.

Trên tập tiếng Việt hiện có 1.570 truy vấn. Đây là tập thực nghiệm nội bộ; cần kiểm tra cách tạo truy vấn và phân tách dữ liệu trước khi diễn giải khả năng khái quát hóa. Quy trình, cấu hình và số liệu chi tiết được ghi trong [README của dataset_build](demo/dataset_build/README.md).

### 3.2. Chỉ số

Với `rank(q)` là thứ hạng của video đúng cho truy vấn `q`, tính từ 1:

- **R@K**: tỷ lệ truy vấn có video đúng trong K kết quả đầu; càng cao càng tốt.
- **MRR**: trung bình `1 / rank(q)`; càng cao càng tốt.
- **MdR**: trung vị thứ hạng; càng thấp càng tốt.
- **MeanR / MnR**: trung bình thứ hạng; càng thấp càng tốt.

Các bảng dùng R@K theo phần trăm và MRR theo thang **0–1**. JSON của pipeline tiếng Việt lưu MRR theo thang 0–100; README đã chuyển về 0–1. Mỗi bảng chỉ trình bày **t2v**; các script MSVD còn hỗ trợ v2t nhưng không đưa vào so sánh ở đây.

Khi so sánh, cần giữ cùng danh sách ứng viên, truy vấn và quy tắc xử lý điểm bằng nhau. Baseline MSVD có thể lọc video theo metadata Qwen nếu file này tồn tại; tùy chọn `--all-videos` thay đổi hành vi đó.

## 4. Phương pháp

### 4.1. Biểu diễn video và truy vấn

Luồng xử lý chung:

```text
Video ──► Lấy mẫu khung hình / mã hóa video ──► Video embeddings ──► Index
  ├────► OCR ──► Văn bản trong khung hình ──► Điểm truy hồi văn bản
  └────► ASR ──► Transcript lời nói ─────────► Điểm truy hồi văn bản

Truy vấn ──► Text embedding + truy hồi văn bản
         ──► Điểm thị giác + OCR/ASR ──► Xếp hạng
         ──► Reranking top-K (thí nghiệm tiếng Việt) ──► Kết quả
```

| Nhánh | Model / cấu hình chính | Phạm vi |
|---|---|---|
| Qwen embedding | `Qwen/Qwen3-VL-Embedding-2B` | MSVD, TextVR, MultiVENT, tiếng Việt |
| CLIP chuẩn | `sentence-transformers/clip-ViT-B-32` | TextVR và artifacts tiếng Việt |
| CLIP đa ngôn ngữ | Text: `sentence-transformers/clip-ViT-B-32-multilingual-v1`; image: `sentence-transformers/clip-ViT-B-32` | MultiVENT và tiếng Việt |
| CLIP baseline | `openai/clip-vit-base-patch32` | MSVD |
| CLIP4Clip | Pipeline mean pooling; checkpoint `clip4clip_msvd` cho kết quả fine-tuned | MSVD |
| LanguageBind | `LanguageBind/LanguageBind_Video_FT` | MSVD |
| X-CLIP | `microsoft/xclip-base-patch32`; checkpoint `xclip_msvd` cho kết quả fine-tuned | MSVD |
| Video reranker | `Qwen/Qwen3-VL-Reranker-2B` | Tiếng Việt |

Qwen dùng embedding 768 chiều trên MSVD/MultiVENT và 1.024 chiều trên TextVR; các nhánh CLIP nói trên dùng 512 chiều. Cần dùng đúng cặp encoder và đúng artifacts: **TextVR v2 dùng CLIP chuẩn, MultiVENT v2 dùng CLIP đa ngôn ngữ**.

FAISS lưu chỉ mục video, nhưng một số evaluator dựng ma trận điểm với toàn bộ ứng viên để tính thứ hạng. Có index không có nghĩa mọi số đo runtime là thời gian gọi FAISS search.

### 4.2. Kết hợp OCR và ASR

Ở các evaluator benchmark, điểm thị giác được chuẩn hóa theo truy vấn rồi cộng bonus từ BM25 của OCR/ASR. Bonus có ngưỡng điểm và điều kiện từ hiếm nhằm giảm ảnh hưởng của các từ phổ biến. Dạng khái quát:

```text
score(q, v) = normalized_visual_score(q, v)
            + weight_ocr × ocr_bonus(q, v)
            + weight_asr × asr_bonus(q, v)
```

Cấu hình không giống nhau giữa các dataset: MultiVENT mặc định dùng trọng số 0,05 và ngưỡng BM25 15; TextVR/MSVD dùng trọng số 0,2 và ngưỡng 1. Xem script và trường `config` trong JSON để xác định cấu hình của từng lần chạy.

Pipeline tiếng Việt còn thử nghiệm kết hợp dense/lexical cho văn bản, cộng bonus và Reciprocal Rank Fusion (RRF). Không nên xem tất cả dòng có tên “fusion” là cùng một công thức hoặc cùng một bộ tham số.

### 4.3. Reranking

Reranker đánh giá lại các ứng viên do bước đầu truy hồi. Artifact Qwen tiếng Việt được báo cáo dùng **top-15**, tối đa **8 frame**, `fps=0.5`, `frame_size=448`, `max_video_tokens=256`, và kết hợp điểm với `alpha=0.5`.

Giao diện demo có cấu hình riêng trong `demo/backend/dataset_search.py` (top-50, alpha 0,6); kết quả thí nghiệm top-15 bên dưới không đại diện trực tiếp cho cấu hình đang phục vụ trên giao diện.

## 5. Kết quả thực nghiệm t2v

Các số liệu được ghi nhận từ kết quả đánh giá và artifacts hiện có. Không chạy lại toàn bộ mô hình trong quá trình cập nhật tài liệu.

### 5.1. MSVD — 670 video, 27.763 truy vấn

| Phương pháp | R@1 | R@5 | R@10 | MRR | MdR | MeanR |
|---|---:|---:|---:|---:|---:|---:|
| CLIP zero-shot | 37,23% | 63,96% | 73,57% | 0,4946 | 3,0 | 20,07 |
| CLIP4Clip fine-tuned | 45,48% | 74,69% | 83,60% | 0,5853 | 2,0 | 10,70 |
| LanguageBind, không fine-tune thêm trong lần chạy này | 54,46% | 80,39% | 87,76% | 0,6607 | 1,0 | 9,53 |
| X-CLIP fine-tuned | 38,27% | 69,87% | 79,98% | 0,5241 | 2,0 | 14,13 |
| Qwen — VLM | **57,64%** | 82,92% | 88,92% | **0,6884** | 1,0 | 8,87 |
| Qwen — fusion | 57,50% | **82,93%** | **88,93%** | 0,6875 | 1,0 | **8,86** |
| OCR | 0,44% | 0,52% | 0,53% | 0,0072 | 670,0 | 533,46 |

OCR chỉ có văn bản ở 218/670 video và không có transcript ASR hữu dụng trong artifacts hiện tại. Fusion giảm R@1 **0,14 điểm phần trăm** so với VLM; kết quả này không chứng minh fusion luôn tốt hơn.

Nguồn: [Qwen/fusion JSON](MSVD_data/evaluation_msvd_results.json) và [baseline results](MSVD_data/msvd_evaluate/results/). Trong `compare.py`, dòng mang tên Qwen3-VL đọc `metrics` của JSON Qwen, tức kết quả fusion; muốn lấy VLM thuần cần đối chiếu `source_metrics`.

### 5.2. TextVR — 2.727 video, 2.727 truy vấn

| Phương pháp | R@1 | R@5 | R@10 | MRR | MdR | MeanR |
|---|---:|---:|---:|---:|---:|---:|
| Qwen — VLM | 25,30% | 42,24% | 49,06% | 0,3383 | 11,0 | 150,77 |
| OCR | 20,50% | 33,48% | 38,47% | 0,2658 | 60,0 | 1.295,28 |
| Qwen + OCR / fusion | **35,68%** | **55,45%** | **62,71%** | **0,4509** | **4,0** | **115,65** |
| CLIP ViT-B/32 | 12,83% | 27,50% | 34,07% | 0,2029 | 38,0 | 222,68 |
| CLIP + OCR / fusion | 26,81% | 45,54% | 52,84% | 0,3573 | 8,0 | 157,49 |

OCR có mặt ở 2.726/2.727 video. Không có transcript ASR, vì vậy fusion trùng kết quả nhánh visual + OCR; không thể dùng lần chạy này để đánh giá lợi ích của ASR. So với Qwen thuần, thêm OCR tăng R@1 **10,38 điểm phần trăm**.

Nguồn: [Qwen JSON](TextVR_data/evaluation_textVR_full_results.json), [CLIP JSON](TextVR_data/evaluation_textVR_full_results_clip_vit_b32.json).

### 5.3. MultiVENT — 1.406 video, 1.406 truy vấn

| Phương pháp | R@1 | R@5 | R@10 | MRR | MdR | MeanR |
|---|---:|---:|---:|---:|---:|---:|
| Qwen — VLM | 31,22% | 61,02% | 73,40% | 0,4448 | 4,0 | 38,52 |
| OCR | 30,94% | 49,86% | 54,13% | 0,3942 | 6,0 | 466,21 |
| ASR | 34,64% | 45,16% | 48,01% | 0,3936 | 25,0 | 558,09 |
| Qwen + OCR | 41,25% | 69,20% | 78,45% | 0,5353 | 2,0 | 35,55 |
| Qwen + ASR | 44,74% | 68,35% | 77,81% | 0,5540 | 2,0 | 34,99 |
| Qwen fusion | **48,58%** | **71,98%** | **79,66%** | **0,5888** | **2,0** | **33,53** |
| CLIP đa ngôn ngữ | 8,46% | 23,68% | 30,80% | 0,1597 | 57,0 | 199,71 |
| CLIP + OCR | 26,67% | 45,95% | 53,41% | 0,3566 | 7,5 | 124,35 |
| CLIP + ASR | 35,42% | 49,93% | 56,76% | 0,4242 | 6,0 | 121,05 |
| CLIP fusion | 41,11% | 58,11% | 64,51% | 0,4898 | 3,0 | 99,72 |

Qwen fusion tăng R@1 **17,36 điểm phần trăm** so với VLM. Cả OCR và ASR đều đóng góp trong lần chạy này, nhưng kết quả gộp chưa cho biết mức cải thiện riêng cho từng ngôn ngữ.

Nguồn: [Qwen JSON](multivent_base_data/evaluation_multivent_full_results.json), [CLIP đa ngôn ngữ JSON](multivent_base_data/evaluate/evaluation_multivent_1k_full_v2_results.json).

### 5.4. Tiếng Việt — 430 clip, 1.570 truy vấn

Kết quả retrieval trên phiên bản hiện tại của 1.570 query:

| Phương pháp | R@1 | R@5 | R@10 | MRR | MdR |
|---|---:|---:|---:|---:|---:|
| Qwen — VLM | 23,57% | 50,70% | 62,80% | 0,3661 | 5,0 |
| Qwen + OCR (bonus) | 32,48% | 61,97% | 73,63% | 0,4589 | 3,0 |
| Qwen + ASR (bonus) | 35,41% | 62,93% | 73,31% | 0,4838 | 3,0 |
| Qwen + OCR + ASR (bonus) | **39,17%** | **68,73%** | **79,17%** | **0,5253** | **2,0** |
| Qwen + OCR + ASR (RRF) | 20,89% | 49,43% | 65,86% | 0,3428 | 6,0 |

| Phương pháp | R@1 | R@5 | R@10 | MRR | MdR |
|---|---:|---:|---:|---:|---:|
| CLIP multilingual | 11,66% | 29,17% | 39,30% | 0,2082 | 18,0 |
| CLIP + OCR (bonus) | 25,03% | 45,41% | 56,18% | 0,3529 | 7,0 |
| CLIP + ASR (bonus) | 27,52% | 47,45% | 56,56% | 0,3725 | 7,0 |
| CLIP + OCR + ASR (bonus) | **30,57%** | **51,40%** | **62,42%** | **0,4129** | **5,0** |
| CLIP + OCR + ASR (RRF) | 14,78% | 38,92% | 50,51% | 0,2678 | 10,0 |

Trong kết quả này, bonus Qwen với OCR và ASR đạt R@5, R@10, MRR và MdR tốt nhất
trong các cấu hình Qwen được liệt kê; ASR đơn lẻ đạt R@1 cao nhất. Trên CLIP,
bonus ba nguồn cho R@5, R@10 và MdR tốt nhất, còn ASR đơn lẻ đạt R@1 và MRR cao
nhất. Thời gian đánh giá: Qwen 60,846 giây (0,0388 giây/query), CLIP 11,658
giây (0,0074 giây/query). Đây là thời gian truy hồi/evaluation được đo, không
bao gồm xử lý video, ASR/OCR hay tạo index.

Nguồn chi tiết và hướng dẫn chạy: [README dataset_build](demo/dataset_build/README.md).

## 6. Thời gian đánh giá

Thời gian trung bình được tính bằng **tổng thời gian đoạn mã được đo / số truy vấn**. Với xử lý theo batch, đây là chi phí trung bình phân bổ cho mỗi truy vấn, không phải độ trễ của một request độc lập.

| Dataset / nhánh | Truy vấn | Tổng thời gian (s) | Trung bình (s/query) |
|---|---:|---:|---:|
| MSVD — Qwen/fusion | 27.763 | 2,227 | 0,0001 |
| MSVD — CLIP | 27.763 | 5,431 | 0,0002 |
| MSVD — CLIP4Clip fine-tuned | 27.763 | 5,395 | 0,0002 |
| MSVD — LanguageBind | 27.763 | 7,443 | 0,0003 |
| MSVD — X-CLIP fine-tuned | 27.763 | 22,533 | 0,0008 |
| TextVR — Qwen | 2.727 | 35,517 | 0,0130 |
| TextVR — CLIP | 2.727 | 12,314 | 0,0045 |
| MultiVENT — Qwen | 1.406 | 245,590 | 0,1747 |
| MultiVENT — CLIP đa ngôn ngữ | 1.406 | 16,134 | 0,0115 |
| Tiếng Việt — Qwen retrieval | 1.570 | 60,846 | 0,0388 |
| Tiếng Việt — CLIP đa ngôn ngữ retrieval | 1.570 | 11,658 | 0,0074 |

Các giá trị trung bình đã làm tròn theo cách hiển thị của evaluator. **Không dùng bảng này để kết luận model nào nhanh hơn theo cùng một chuẩn benchmark**, vì:

- MSVD Qwen có cache caption embedding (`msvd_caption_emb.npz`). Timer bao gồm đoạn encode/load cache đến tính scores và metrics; khi cache miss, quá trình tải encoder có thể nằm trong đoạn đo.
- Các baseline MSVD đo encoding truy vấn và scoring sau khi tải model; không gồm toàn bộ bước tính metrics, ghi file và chuẩn bị video.
- TextVR/MultiVENT đo encoding truy vấn và raw scoring; fusion và báo cáo nằm ngoài đoạn đo.
- Reranking tiếng Việt có cache điểm, frame và vision features. Artifact ghi `vision_cache=true`, nhưng thời gian 71,688 giây tự nó không xác định được cache hit rate hay chi phí chạy từ đầu.
- Video embedding/OCR/ASR được chuẩn bị offline. Các số đo trên không bao gồm toàn bộ pipeline từ video thô; chưa có một cấu hình phần cứng, warm-up và batch size đồng nhất được ghi kèm cho tất cả lần chạy.

Để benchmark tốc độ công bằng, cần báo cáo riêng cold/warm cache, cố định phần cứng và batch size, đồng bộ GPU khi đo, chạy lặp lại và bổ sung p50/p95 cho kịch bản phục vụ từng request.

## 7. Chạy và tái lập

### 7.1. Môi trường

Các ví dụ dưới đây chạy bằng PowerShell tại repository root. Cài Python, FFmpeg/FFprobe và PyTorch phù hợp với thiết bị; OCR có thể cần môi trường Docker riêng. Dependency được quản lý theo từng thành phần, chưa có lockfile chung bảo đảm tái lập toàn repo.

```powershell
cd C:\Users\ADMIN\Desktop\tan

# Dependency pipeline MSVD
python -m pip install -r .\MSVD_data\requirements.txt

# Dependency pipeline tiếng Việt; nên dùng môi trường riêng khi cần
python -m pip install -r .\demo\dataset_build\requirements.txt
```

Không cần cài cả hai vào cùng một môi trường. Đọc README tương ứng trước khi chạy TextVR, MultiVENT hoặc các baseline có dependency riêng.

### 7.2. Chuẩn bị dữ liệu và artifacts

Thứ tự thực hiện: **annotation/video → video embedding/index → OCR/ASR → evaluation**. Nếu đã có artifacts hợp lệ, có thể chạy trực tiếp evaluation.

Ví dụ tải MSVD, chỉ định output để tránh đường dẫn lồng `MSVD_data/MSVD_data` do giá trị mặc định của downloader:

```powershell
python .\MSVD_data\down_msvd.py --output .\MSVD_data --splits train val test
python .\MSVD_data\processing\video_processing.py
```

Với dataset khác, dùng downloader và processor trong README riêng. Không trộn index, embeddings và metadata giữa model/dataset. Thứ tự video và số dòng metadata phải khớp với embedding; cùng số chiều không đủ để bảo đảm tương thích.

### 7.3. Đánh giá các benchmark

Chạy sau khi đã chuẩn bị đúng artifacts đầu vào:

```powershell
# MSVD: Qwen và fusion
python .\MSVD_data\evaluate\evaluation_msvd.py

# TextVR: Qwen / CLIP chuẩn
python .\TextVR_data\evaluate\evaluation_textVR_full.py
python .\TextVR_data\evaluate\evaluation_textVR_full_v2.py

# MultiVENT: Qwen / CLIP đa ngôn ngữ
python .\multivent_base_data\evaluate\evaluate_multivent_1K_full.py
python .\multivent_base_data\evaluate\evaluate_multivent_1k_full_v2.py
```

MSVD Qwen dùng chung helper với evaluator TextVR, nên cần giữ cấu trúc `TextVR_data/` khi chạy.

Ví dụ baseline MSVD, sau khi tạo video features bằng processor tương ứng:

```powershell
python .\MSVD_data\msvd_evaluate\clip\clip_evaluate.py
python .\MSVD_data\msvd_evaluate\languagebind\languagebind_evaluate.py
python .\MSVD_data\msvd_evaluate\clip4clip\clip4clip_evaluate.py --checkpoint .\MSVD_data\msvd_evaluate\checkpoints\clip4clip_msvd
python .\MSVD_data\msvd_evaluate\xclip\xclip_evaluate.py --checkpoint .\MSVD_data\msvd_evaluate\checkpoints\xclip_msvd
```

Checkpoint đánh giá phải khớp checkpoint đã tạo features. Các evaluator kiểm tra định danh model; đổi checkpoint thì cần tạo lại features tương ứng. Xem [hướng dẫn baseline](MSVD_data/msvd_evaluate/README.md) cho processing, fine-tuning và các tùy chọn CLI.

### 7.4. Pipeline tiếng Việt và demo

```powershell
cd C:\Users\ADMIN\Desktop\tan\demo
python -m dataset_build.evaluate.evaluate_queries
python -m dataset_build.evaluate.evaluate_queries_v2
```

Các bước lọc nguồn, tải video, cắt clip, ASR/OCR, tạo truy vấn và embedding được mô tả trong [README dataset_build](demo/dataset_build/README.md). Dùng `--help` của từng script để xem cấu hình hiện hành trước khi chạy reranking tốn tài nguyên.

Backend dùng Flask, cung cấp `POST /dataset/search`, `GET /dataset/info`, phục vụ clip và frontend. Sau khi có artifacts Qwen/OCR/ASR của tập tiếng Việt:

```powershell
cd C:\Users\ADMIN\Desktop\tan
python -m pip install flask flask-cors
python .\demo\backend\app.py
```

Truy cập `http://localhost:5000`. Backend tải corpus/model khi cần và có cache trong bộ nhớ; request đầu tiên có thể có thời gian khác các request sau. Đây là ứng dụng demo nghiên cứu, không phải một triển khai production đã được benchmark tải.

## 8. Artifacts và các điểm cần kiểm tra

| Thành phần | Vị trí artifacts chính |
|---|---|
| MSVD Qwen/OCR/ASR | `MSVD_data/processing/data/` |
| MSVD baseline | `MSVD_data/msvd_evaluate/{features,checkpoints,results}/` |
| TextVR | `TextVR_data/processing/data/` và JSON kết quả ở root dataset |
| MultiVENT | `multivent_base_data/processing/data/`; kết quả Qwen ở root, v2 ở `evaluate/` |
| Tiếng Việt | `demo/dataset_build/processing/json/`, `demo/dataset_build/evaluate/results/` |

Một số điểm trong trạng thái mã nguồn hiện tại ảnh hưởng trực tiếp đến khả năng tái lập:

- **MSVD OCR Docker:** Dockerfile yêu cầu `requirements-ocr.txt` ở root build context, nhưng repo hiện không có file này tại root. Cần bổ sung dependency đúng hoặc sửa cấu hình build trước khi dùng pipeline Docker đó.
- **TextVR OCR:** evaluator mặc định đọc `metadata_textvr_ocr_2.json`, trong khi processor OCR tạo `metadata_textvr_ocr.json`. Kiểm tra input thực tế, không mặc định rằng chạy OCR xong sẽ thay đổi nguồn mà evaluator đang dùng.
- **MultiVENT CLIP:** dùng đồng bộ `index_multivent_clip_vit_b32_multilingual.faiss`, `embeddings_multivent_clip_vit_b32_multilingual.npy` và `metadata_multivent_clip_vit_b32_multilingual.json`.
- **Cache:** lưu trạng thái cache cùng kết quả; đổi model, query instruction, caption hoặc dữ liệu thì kiểm tra lại tính hợp lệ của cache.
- **Kết quả mới:** lưu cả cấu hình và JSON riêng trước khi chạy lại vì các output mặc định có thể bị ghi đè.

## 9. Giới hạn và hướng phát triển

Kết quả hiện có cho thấy lợi ích của OCR/ASR phụ thuộc mạnh vào dữ liệu: rõ trên MultiVENT/TextVR nhưng không tăng R@1 trên MSVD. Chưa thể quy toàn bộ chênh lệch cho kiến trúc model vì các nhánh khác nhau về pretraining, fine-tuning, encoder, số frame, chiều embedding và cấu hình retrieval.

Các bước tiếp theo để củng cố kết luận nghiên cứu:

1. Cố định manifest video/query và lưu hash, revision model, phiên bản thư viện, GPU/CPU, seed, batch size cùng từng lần chạy.
2. Tách validation/test cho chọn trọng số fusion, top-K và alpha; tránh chọn tham số theo kết quả test rồi coi đó là ước lượng độc lập.
3. Chạy ablation có kiểm soát: visual, OCR, ASR, từng tổ hợp fusion và reranking trên cùng tập ứng viên.
4. Báo cáo kết quả theo ngôn ngữ, loại truy vấn và mức độ đầy đủ OCR/ASR; phân tích ví dụ truy hồi sai.
5. Bổ sung khoảng tin cậy, kiểm định trên cùng tập truy vấn và benchmark runtime thống nhất. Các bảng hiện tại chưa cung cấp bằng chứng về ý nghĩa thống kê.
6. Hoàn thiện dependency, kiểm tra đường dẫn và quy trình tái tạo artifacts trước khi đóng gói bản phát hành.

## 10. Tài liệu và quyền sử dụng

Repo có báo cáo khóa luận `Bao_cao_Khoa_luan_Hua_Manh_Tan.docx` và đề cương PDF tại thư mục gốc. README này mô tả mã nguồn và kết quả thực nghiệm; không thay thế nội dung học thuật và danh mục tài liệu tham khảo của báo cáo.

Video, annotation và model checkpoint thuộc các nguồn khác nhau, có thể có điều khoản riêng. Việc xuất hiện trong workspace không đồng nghĩa với quyền phân phối lại. Kiểm tra giấy phép của từng nguồn trước khi chia sẻ dữ liệu/model; các video, checkpoint và artifacts lớn cũng có thể không được lưu trong Git.
