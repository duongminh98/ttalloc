# Chạy thật trên MATH-500 ở quỹ 50%

Hai phương pháp giải cùng 500 câu MATH-500 với ba seed. Qwen3-1.7B chạy trên RTX 3090 qua hai đợt thuê. Mỗi lượt có quỹ 1.199.749 token và tối đa 36 câu hoạt động đồng thời. Bộ nhớ đệm prefix được đặt lại trước mỗi lượt. Mô phỏng tham chiếu dùng cùng câu hỏi, quỹ, thứ tự nạp và giới hạn số câu đồng thời.

[Cấu hình đã khóa](../configs/locked/e5_online_branch_priority.yaml)

## Kết quả sinh trực tiếp

| Seed | Phương pháp | Câu đúng | Độ chính xác | Token dùng | Thời gian |
|---:|---|---:|---:|---:|---:|
| 0 | DEER | 427/500 | 85,40% | 1.142.151 | 56,7 phút |
| 0 | Phương pháp thích ứng | 420/500 | 84,00% | 1.199.567 | 58,8 phút |
| 1 | DEER | 428/500 | 85,60% | 1.199.672 | 60,7 phút |
| 1 | Phương pháp thích ứng | 431/500 | 86,20% | 1.090.048 | 39,4 phút |
| 2 | DEER | 422/500 | 84,40% | 1.199.533 | 43,2 phút |
| 2 | Phương pháp thích ứng | 426/500 | 85,20% | 1.199.683 | 44,3 phút |

Độ chính xác trung bình là 85,13% với DEER và 85,13% với Phương pháp thích ứng. Chênh lệch ghép cặp là 0,00 điểm phần trăm. Khoảng bootstrap 95% theo câu hỏi từ −1,67 đến +1,67 điểm phần trăm. Phép lấy mẫu giữ cùng câu hỏi và ba seed giữa hai phương pháp.

Cả hai phương pháp đúng 1.277 trên 1.500 lượt câu. Tổng token qua ba seed là 3.541.356 với DEER và 3.489.298 với Phương pháp thích ứng. Bộ xếp hạng được gọi 10 lần trên seed 0 và 2, với 30 lượt xếp hạng câu. Ở seed 1 không có lần gọi bộ xếp hạng. Các lượt chạy dùng cùng loại GPU qua hai đợt thuê.

## Đối chiếu với mô phỏng

| Phương pháp | Trung bình chạy thật | Trung bình mô phỏng | Dải chấp nhận | Chạy thật − mô phỏng (điểm %) | Trong dải |
|---|---:|---:|---:|---:|---|
| DEER | 85,13% | 83,22% | 82,00% đến 84,33% | +1,92 | Không |
| Phương pháp thích ứng | 85,13% | 83,31% | 82,20% đến 84,40% | +1,82 | Không |

**G3 không đạt ở quỹ 50%.** Cả sáu lượt nằm trong quỹ. Dải chấp nhận lấy từ 2.000 bộ, mỗi bộ gồm ba lần rút từ 200 lượt mô phỏng của từng phương pháp. G3 yêu cầu cả hai phương pháp nằm trong dải và có độ chênh tuyệt đối với trung bình mô phỏng tối đa 3 điểm phần trăm. So sánh hai phương pháp trên GPU đo chênh lệch độ chính xác khi sinh trực tiếp. G3 đo độ khớp giữa mô phỏng và sinh trực tiếp cho từng phương pháp.

Lưới quỹ 50% dùng ba lượt đã lưu từ đợt đầu và ba lượt chạy mới. Lưới 40% có kết quả riêng. [Kết quả quỹ 40%](ket-qua-e5-quy-40.md)

Đã xác minh 3.000 dòng chạy thật, 400 dòng mô phỏng và kết quả G3. Thư mục `runs/20261211-054511_eval-test-e5_online_branch_priority_f1b8b7d5a17a` trong kho dữ liệu riêng, revision `52a8ba8f1dfb6bf0925a70c967886c1a73d31b43`.

[Tiêu chí G3 trong kế hoạch](PLAN.md#74-cổng-quyết-định)
