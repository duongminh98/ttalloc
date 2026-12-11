# Đánh giá bổ sung P3 với Phương pháp thích ứng

Phương pháp thích ứng giữ quy tắc dừng của DEER và dùng bộ ước lượng có hiệu chỉnh theo nhãn trung bình sáu lượt để ưu tiên các câu muốn giải tiếp khi thiếu quỹ. Mô hình chủ, lời nhắc, cách đếm token và tham số DEER giữ theo lần P3 trước. Đối chứng và ứng viên sử dụng cùng hạn mức mỗi câu tại mỗi quỹ, được hiệu chỉnh theo DEER gốc.

Cấu hình khóa ghi SHA-256 của các tệp thuộc ba mô hình dự đoán và của tệp hệ số hiệu chỉnh. Trước khi đánh giá, đã đối chiếu 12.800 kết quả xác thực với bản đã chạy trước đó, gồm điểm dừng, số token suy luận, số lần gợi đáp án và kết quả chấm. Các trường này khớp từng câu. Phép thử dùng cùng 560 câu, năm lượt giải đã ghi mỗi câu và 200 lần rút ghép cặp tại mỗi mức quỹ như lần P3 đầu tiên. Hai lần đánh giá dùng cùng snapshot của tập kiểm tra.

Việc đánh giá lại thực hiện theo xác nhận của người dùng. Kết quả là đối chiếu bổ sung trên cùng tập kiểm tra đã dùng. Kết quả ban đầu và trạng thái cổng G2 được ghi riêng.

## Độ chính xác và token

| Quỹ (% của Full) | Độ chính xác DEER | Độ chính xác Phương pháp thích ứng | Chênh lệch Phương pháp thích ứng − DEER (điểm %) | Khoảng chênh lệch hiệu chỉnh (điểm %) | Token DEER | Token Phương pháp thích ứng |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20% | 64,81% | 63,47% | −1,34 | [−3,26; +0,53] | 668.661 | 668.678 |
| 30% | 72,86% | 73,42% | +0,56 | [−0,07; +1,29] | 1.003.119 | 1.003.130 |
| 40% | 76,06% | 76,37% | +0,31 | [+0,03; +0,65] | 1.337.566 | 1.337.579 |
| 50% | 77,71% | 77,77% | +0,05 | [−0,08; +0,21] | 1.671.998 | 1.672.001 |
| 70% | 78,88% | 78,88% | 0,00 | [0,00; 0,00] | 2.069.973 | 2.069.973 |
| 100% | 78,88% | 78,88% | 0,00 | [0,00; 0,00] | 2.069.973 | 2.069.973 |

Token là trung bình mỗi lô 560 câu, làm tròn đến đơn vị. Chênh lệch độ chính xác tính trước khi làm tròn. Khoảng chênh lệch dùng 30.000 mẫu bootstrap ghép cặp theo câu hỏi, hiệu chỉnh Bonferroni qua sáu mức quỹ cho độ tin cậy đồng thời 95%. Tất cả các lô đều nằm trong hạn mức. Đối chứng DEER khớp với lần P3 trước trên cả 672.000 kết quả ghép cặp, gồm đúng sai, các loại token, số lần gợi đáp án và điểm dừng. Hai phương pháp khớp trên tất cả trường ghi nhận của 224.000 cặp ở quỹ 70% và 100%.

## Phân tích kết quả

- Ở quỹ 20%, trung bình mỗi lô có 24,43 câu chuyển từ sai sang đúng và 31,94 câu chuyển từ đúng sang sai, tính từ DEER sang Phương pháp thích ứng. Trong các câu dùng ít token suy luận hơn so với DEER, 30,15 câu chuyển từ đúng sang sai. Tổng token chỉ tăng khoảng 17 token mỗi lô. Chênh lệch quan sát đến từ việc phân bổ lại token giữa các câu.
- Ở quỹ 40%, khoảng chênh lệch hiệu chỉnh nằm trên 0 và mức tăng trung bình tương đương 1,76 câu mỗi lô. Ở quỹ 20%, 30% và 50%, khoảng chênh lệch vẫn chứa 0. Ở hai mức cao nhất, thứ tự ưu tiên mới cho kết quả giống hệt DEER.
- So với bộ phân bổ độc lập đã dùng trong P3 ban đầu, bản kết hợp tăng 0,71, 1,76, 0,95 và 0,31 điểm phần trăm ở quỹ 20%, 30%, 40% và 50%, với lượng token tương đương. Ở quỹ 70% và 100%, bản kết hợp giảm 1,62 và 1,72 điểm phần trăm, đồng thời dùng ít hơn khoảng 270.218 và 322.320 token mỗi lô.

Kết quả cho thấy lợi thế nhỏ ở một mức quỹ trên tập P3 đã dùng. Cần một tập độc lập để xác nhận khả năng lặp lại của lợi thế này. Phép chấm bổ sung dùng bản kết hợp giữ quy tắc dừng của DEER. Kết quả của bộ phân bổ độc lập và trạng thái G2 của lần đánh giá ban đầu được lưu trong [báo cáo P3 năm seed](ket-qua-p3-nam-seed.md).

## Tệp tái lập

- Cấu hình khóa mã `9af4611fc162`. [Cấu hình](../configs/locked/p3_branch_priority_six_rollout_five_seeds.yaml)
- Kết quả từng câu và `summary.json` trong `runs/20261206-091653_eval-test-p3_branch_priority_six_rollout_five_seeds_9af4611fc162/`.
- Bảng tổng hợp, đối chiếu ghép cặp và phân rã trong `runs/p3-branch-priority-paired-20261205/`. Thư mục gồm `means.csv`, `paired.csv`, `mechanism.csv`, `comparison-manifest.json` và `compare.py`.
