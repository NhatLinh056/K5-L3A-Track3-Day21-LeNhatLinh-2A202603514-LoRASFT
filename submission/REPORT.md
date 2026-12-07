# LAB 21 · Báo cáo (1 trang)

Nhóm: Lê Nhật Linh (cá nhân) · Máy: Google Colab Tesla T4 (GPU, fp16) · Adapter: live do cá nhân tự train
Đường: LogiX · Model: Qwen/Qwen3-0.6B
Repo: K5-L3A-Track3-Day21-LeNhatLinh-2A202603514-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: Google Drive (`MyDrive/Lab21_LoRASFT/` — `adapters/n21-lora` và `gguf/n21-*.gguf`; cần gắn link chia sẻ công khai) · Công cụ AI đã dùng: Antigravity (Gemini)

## 1 · Mask audit
Ở chế độ `decision` trên mẫu `A-0002` (decision 3/4), chỉ quyết định cuối cùng của trợ lý (`<tool_call>...</tool_call><|im_end|>`, chiếm 37 / 1194 token = 3.1%) được tính loss, còn system prompt, schema tool, câu hỏi người dùng, các lượt trước và `<tool_response>` đều bị loại (`-100`). Kết quả tool tuyệt đối không mang loss vì đó là observation từ môi trường SQLite; train lên nó sẽ dạy model tự bịa kết quả thay vì gọi tool (ngược lại, `--mode everything` tính loss lên cả 1194 / 1194 token). Tách mỗi quyết định một dòng đảm bảo `prompt_alignment_ok = True` (inference prompt là prefix khớp text train), trong khi render cả trajectory chỉ khớp ở 1/4 lượt cuối.

## 2 · Train
Config: r=16, α=32, target_modules=all-linear, lr=2e-4, dropout=0.05, epochs=1.0, effective_batch=8, seed=21 · rows: 1,040 (từ 1,058 → 782 PASS → 727 khử trùng, tách theo `task_id` không rò rỉ dev; 34,400 / 1,118,648 token supervised = 3.08%; 10,092,544 / 606,142,464 tham số train = 1.67%) · thời gian: 12.2 phút (730.6s, 130 steps).
Training loss giảm đều từ 0.6454 (step 5) xuống 0.0044 (step 130), nhưng không thể dùng loss để kết luận chất lượng vì loss thấp trên phân phối train không đảm bảo model tuân thủ đúng toàn bộ chuỗi gọi tool và state cuối SQLite trên tập dev (cần đo trực tiếp ở Bước 3).

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3)

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | few | 0.37 | 10599 |
| adapted | zero | 1.00 | 2986 |
| regression: contract còn lại | base → adapted | 0.13 → 0.13 | |

(Chấm live trên 30 dev tasks mỗi contract, `k = 3`; `base-tool-zero` đạt `pass^1 = 0.20`, `pass^3 = 0.13`, 8,897 tok/solved; `base-tool-few` đạt `pass^1 = 0.39`, `pass^3 = 0.37`, 10,599 tok/solved; `adapted-tool-zero` đạt `pass^1 = 1.00`, `pass^3 = 1.00`, 2,986 tok/solved; SQL regression giữ `delta = 0.0` và tỉ lệ format SQL tăng 0.66 → 0.88.)
Kết luận: LoRA SFT thắng áp đảo prompt tốt nhất của base (`few-shot`) trên contract `tool` (`pass^3` tăng từ 0.37 lên 1.00), đồng thời giảm ~3.55× chi phí token mỗi lượt giải đúng (10,599 → 2,986 tok/solved nhờ bỏ được 4 ví dụ khỏi prompt, giảm 1,924 → 1,033 prompt tok/call) và không làm tụt điểm contract SQL không được train (0.13 → 0.13).

## 4 · Export
| file | MB | pass^k |
|---|---|---|
| trước export (HF, cùng 5 task) | — | 1.00 |
| n21-f16.gguf | 1198.2 | 1.00 |
| n21-Q4_K_M.gguf | 396.7 | 1.00 |

Export sang GGUF và lượng tử hoá `Q4_K_M` (giảm dung lượng ~3× từ 1198.2 MB xuống 396.7 MB) không làm mất điểm nào trên lát cắt 5 dev task (`pass^3 = 1.00`, `pass^1 = 1.00`, `format = 1.00`, `same_task_ids = True`). Chat template được nhúng nguyên vẹn trong file GGUF (`template_in_gguf = True`, `template_kwargs_sent = True`).

## 5 · Điều chúng tôi chưa chắc
Bước 3 chấm trên lát cắt `--limit 30` / 60 dev tasks mỗi contract (`--batch 4` để tránh OOM trên T4), còn Bước 4 chấm trên lát cắt nhỏ `--limit 5` dev tasks (15 episodes/file, chỉ xuất `f16` và `Q4_K_M`, chưa chạy `Q8_0`), nên sai số lấy mẫu trên dev vẫn còn lớn hơn khi chấm full 60 task. Phép đo mới chạy với `k = 3`, một seed cố định (`21`), một cấu hình mặc định (chưa sweep rank/lr) trên dữ liệu synthetic LogiX-VN; ngoài ra link Google Drive chứa adapter và GGUF cần được bật chia sẻ công khai trước khi chốt nộp bài.
