# Kết quả đánh giá P3 trên năm lượt giải

Đánh giá dùng 560 câu kiểm tra, mỗi câu có năm lượt giải đã ghi. Hai bộ LightGBM lưu từ P2 dùng 500 và 1.000 câu huấn luyện theo cùng quy trình. Tất cả phương pháp chung 200 lượt rút ở mỗi mức quỹ. Cấu hình và tham số được chốt trước khi chạy tập kiểm tra. Phạm vi này gồm 2.800 chuỗi, so với 4.480 chuỗi của kế hoạch tám lượt.

## Chất lượng dự đoán

| Bản huấn luyện | AUROC khi dừng | Log-loss | ECE lớn nhất | Spearman lợi ích |
|---|---:|---:|---:|---:|
| 500 câu | 0,8999 | 0,4499 | 0,0749 | 0,2038 |
| 1000 câu | 0,9002 | 0,4613 | 0,0793 | 0,2235 |

Bản 1.000 câu có tương quan lợi ích cao hơn và log-loss cao hơn bản 500 câu trên tập kiểm tra. Điều này khác với tập xác thực ở P2, nơi log-loss giảm khi tăng dữ liệu.

## Độ chính xác và lượng token

| Ngân sách | DEER | 500 câu | 1.000 câu | Token DEER | Token bản 1.000 |
|---|---:|---:|---:|---:|---:|
| 20% | 64,81% | 62,21% | 62,76% | 668.661 | 668.698 |
| 30% | 72,86% | 72,06% | 71,66% | 1.003.119 | 1.003.145 |
| 40% | 76,06% | 75,21% | 75,42% | 1.337.566 | 1.337.580 |
| 50% | 77,71% | 76,96% | 77,46% | 1.671.998 | 1.671.982 |
| 70% | 78,88% | 80,49% | 80,50% | 2.069.973 | 2.340.191 |
| 100% | 78,88% | 80,86% | 80,60% | 2.069.973 | 2.392.293 |

Cổng G2 chưa đạt trên phạm vi năm lượt. Bản 1.000 câu thấp hơn DEER ở tất cả mức ngân sách từ 20% đến 50%. Ở 70% và 100%, độ chính xác quan sát được cao hơn và lượng token thực dùng cũng cao hơn. Các khoảng hiệu chỉnh khi so ghép cặp bản 500 và 1.000 câu đều chứa 0.

## Phân rã và phân tích thành phần

Khi bộ điều khiển dùng đường cong lợi ích thực nghiệm từ các lượt khác của cùng câu, mức tăng lớn nhất so với phương pháp học được là 2,21 điểm phần trăm, tại ngân sách 30%. Kết quả thay đổi theo ngân sách và lượng token tiêu thụ.

19 biến thể đã được chạy ở sáu mức ngân sách. Các chênh lệch theo từng cấu hình, lượng token và khoảng tin cậy nằm trong bảng ghép cặp. Phân tích thành phần phục vụ diễn giải các kết quả đã khóa.

Mô phỏng dùng điểm ghi gần nhất trong giới hạn độ dài và có thể chọn điểm chuyển ý ghi được kế tiếp. Chạy thật sinh chuỗi mới và có biến thiên lấy mẫu. Thời gian hệ thống, đồng bộ và tác động KV cache cần được đo khi chạy thật.

Tệp chi tiết nằm trong `runs/p3-five-seed-prep-20261204/` gồm báo cáo bảng và hình, kết quả ghép cặp, chỉ số chất lượng dự đoán và biên bản snapshot.
