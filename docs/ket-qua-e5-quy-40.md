# Chạy thật trên MATH-500 ở quỹ 40%

Hai phương pháp giải cùng 500 câu MATH-500 với ba seed. Qwen3-1.7B chạy trên RTX 3090. Mỗi lượt có quỹ 959.799 token và tối đa 43 câu hoạt động đồng thời. Bộ nhớ đệm prefix được đặt lại trước mỗi lượt. Mô phỏng tham chiếu dùng cùng câu hỏi, quỹ, thứ tự nạp và giới hạn số câu đồng thời.

[Cấu hình đã khóa](../configs/locked/e5_online_branch_priority_40.yaml)

## Kết quả sinh trực tiếp

| Seed | Phương pháp | Câu đúng | Độ chính xác | Token dùng | Thời gian |
|---:|---|---:|---:|---:|---:|
| 0 | DEER | 384/500 | 76,80% | 959.758 | 33,7 phút |
| 0 | Phương pháp thích ứng | 414/500 | 82,80% | 959.471 | 30,7 phút |
| 1 | DEER | 399/500 | 79,80% | 959.542 | 28,1 phút |
| 1 | Phương pháp thích ứng | 407/500 | 81,40% | 959.677 | 30,2 phút |
| 2 | DEER | 382/500 | 76,40% | 959.733 | 39,7 phút |
| 2 | Phương pháp thích ứng | 408/500 | 81,60% | 959.681 | 29,4 phút |

Độ chính xác trung bình là 77,67% với DEER và 81,93% với Phương pháp thích ứng. Chênh lệch ghép cặp là +4,27 điểm phần trăm. Khoảng bootstrap 95% theo câu hỏi từ +2,60 đến +5,93 điểm phần trăm. Phép lấy mẫu giữ cùng câu hỏi và ba seed giữa hai phương pháp.

Tổng thời gian xử lý ba seed là 101,5 phút với DEER và 90,3 phút với Phương pháp thích ứng. Bước xếp hạng được gọi 19 lần, xử lý 224 lượt câu và mất tổng cộng 0,53 giây. Các số đo này lấy từ một máy và một thứ tự chạy cố định.

## Đối chiếu với mô phỏng

| Phương pháp | Trung bình chạy thật | Trung bình mô phỏng | Dải chấp nhận | Chạy thật − mô phỏng (điểm %) | Trong dải |
|---|---:|---:|---:|---:|---|
| DEER | 77,67% | 74,93% | 72,00% đến 77,40% | +2,74 | Không |
| Phương pháp thích ứng | 81,93% | 77,77% | 75,60% đến 79,73% | +4,16 | Không |

**G3 không đạt ở quỹ 40%.** Cả sáu lượt nằm trong quỹ. Dải chấp nhận lấy từ 2.000 bộ, mỗi bộ gồm ba lần rút từ 200 lượt mô phỏng của từng phương pháp. G3 yêu cầu cả hai phương pháp nằm trong dải và có độ chênh tuyệt đối với trung bình mô phỏng tối đa 3 điểm phần trăm. So sánh hai phương pháp trên GPU đo chênh lệch độ chính xác khi sinh trực tiếp. G3 đo độ khớp giữa mô phỏng và sinh trực tiếp cho từng phương pháp.

Kết quả áp dụng cho lô MATH-500 và mức quỹ 40% đã chọn sau khi khảo sát mô phỏng. Lưới 50% đã khóa theo kế hoạch ban đầu được lưu riêng.

Đã xác minh 3.000 dòng chạy thật, 400 dòng mô phỏng và kết quả G3. Thư mục `runs/20261210-174132_eval-test-e5_online_branch_priority_40_21e79755f1ef` trong kho dữ liệu riêng, revision `d1136c004b324506cfa49f371cc4aab1d07041c6`.

[Tiêu chí G3 trong kế hoạch](PLAN.md#74-cổng-quyết-định)
