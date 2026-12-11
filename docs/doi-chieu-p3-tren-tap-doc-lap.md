# Đối chiếu bản phân bổ token trên tập toán độc lập

## Thiết kế trước khi chấm

Dùng tập `test_clean` đã khóa trong kế hoạch, gồm 30 câu AIME 2026 và 33 câu HMMT tháng 2/2026. Các câu xuất hiện sau khi Qwen3 được phát hành. Đã kiểm tra mã băm danh sách và xác nhận không có ID chung với các tập huấn luyện, xác thực và kiểm tra P3. Nhật ký các lần đánh giá trước không có lần dùng `test_clean` để chọn mô hình hoặc tham số. [Danh sách câu](../splits/test_clean.json) · [Nhật ký đánh giá](test-log.md)

- So DEER với Phương pháp thích ứng, dùng cùng quy tắc dừng của DEER và xếp hạng yêu cầu giải tiếp khi thiếu quỹ. Tái sử dụng đúng mô hình, hệ số hiệu chỉnh và tham số đã dùng trong lần đánh giá bổ sung của P3.
- Ghi 8 lượt giải mỗi câu với Qwen3-1.7B theo cấu hình ghi dữ liệu của P3. Kiểm tra đủ 504 khóa câu và seed cùng các bất biến của log trước khi chấm. Mô phỏng 200 lần rút ghép cặp mỗi mức quỹ, dùng chung lượt giải và hạn mức mỗi câu cho hai phương pháp. Hạn mức hiệu chỉnh từ lượng token của DEER.
- Mức chính là quỹ 40%, nơi Phương pháp thích ứng cải thiện ở phép thử P3. Đo chênh lệch độ chính xác bằng điểm phần trăm, với khoảng tin cậy 95% từ 30.000 mẫu bootstrap ghép cặp theo câu hỏi. Xác nhận lợi thế trên tập này nếu cận dưới lớn hơn 0 và cả hai phương pháp đều trong quỹ. Báo cáo thêm tổng token thực dùng để đối chiếu mức chi tiêu. Các mức 20%, 30%, 50%, 70% và 100% dùng để mô tả và ghi riêng.

Tập độc lập có 63 câu. Tám lượt giải cho mỗi câu giúp đo biến động do quá trình sinh, còn đơn vị suy luận thống kê vẫn là câu hỏi. Nếu khoảng chênh lệch chứa 0, kết quả được ghi là chưa đủ bằng chứng xác nhận lợi thế.

Ước tính trước khi chấm từ độ phân tán chênh lệch theo câu ở quỹ 40% trên P3. Với giả định mức tăng và độ phân tán giữ nguyên, khoảng 95% ở 63 câu có nửa độ rộng xấp xỉ 0,68 điểm phần trăm. Xác suất phát hiện mức tăng 0,31 điểm phần trăm bằng phép kiểm hai phía xấp xỉ 15% theo xấp xỉ chuẩn. Đây là dự báo từ P3, còn tập độc lập có thể có mức tăng và độ phân tán khác.

[Cấu hình đề xuất](../configs/experiments/p3_branch_priority_independent.yaml) · [Kết quả P3 làm mốc](ket-qua-p3-bo-uoc-luong-sau-luot.md)

## Phạm vi chấm thực tế

Khi hết thời gian ghi, kho riêng đã lưu 192 lượt giải. Hai seed 0 và 1 có đủ mỗi seed 63 câu. Seed 2 có 62 câu và seed 3 có 4 câu. Người dùng duyệt chấm rút gọn với hai seed đầy đủ. Việc chọn seed dựa trên độ bao phủ của danh sách câu đã khóa trước khi chấm. Giữ nguyên 63 câu, sáu mức quỹ, 200 lần rút ghép cặp mỗi mức, tham số hai phương pháp và phép kiểm chính 40%.

Đã xác minh đủ 126 lượt giải và 10.058 điểm ghi. Độ dài suy luận trung bình là 16.645 token mỗi lượt. Bốn lượt chạm độ dài ghi tối đa 32.768 token. [Cấu hình khóa hai seed](../configs/locked/p3_branch_priority_independent_2_seeds.yaml)

## Kết quả

| Quỹ (% của Full) | Độ chính xác DEER | Độ chính xác Phương pháp thích ứng | Chênh lệch Phương pháp thích ứng − DEER (điểm %) | Token DEER | Token Phương pháp thích ứng |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20% | 12,67% | 15,03% | +2,36 | 209.693 | 209.677 |
| 30% | 17,33% | 17,90% | +0,58 | 314.644 | 314.659 |
| **40%** | **21,22%** | **22,48%** | **+1,25** | **419.589** | **419.600** |
| 50% | 24,33% | 24,54% | +0,21 | 524.524 | 524.506 |
| 70% | 25,94% | 25,95% | +0,02 | 722.689 | 722.665 |
| 100% | 26,13% | 26,13% | 0,00 | 738.568 | 738.568 |

Token là trung bình mỗi lô 63 câu, làm tròn đến đơn vị. Chênh lệch độ chính xác được tính trước khi làm tròn. Hai phương pháp dùng chung hạn mức mỗi câu ở mỗi mức quỹ và chênh dưới 25 token trung bình mỗi lô. Tất cả 2.400 lô nằm trong hạn mức. Đã đối chiếu khóa câu hỏi, seed, lần rút và quỹ của 75.600 cặp đầu ra. Ở quỹ 100%, hai phương pháp khớp ở mọi trường ghi lại trên 12.600 cặp.

Ở mức chính 40%, Phương pháp thích ứng đạt 22,48% so với 21,22% của DEER. Mức tăng +1,25 điểm phần trăm tương đương 0,79 câu đúng thêm mỗi lô. Khoảng bootstrap ghép cặp 95% theo câu hỏi chạy từ −0,09 đến +3,12 điểm phần trăm. Phép thử rút gọn chưa xác nhận được lợi thế vì khoảng chênh lệch chứa 0. Hướng chênh lệch quan sát ở quỹ 40% giống lần P3 trước.

Mức 20% có chênh lệch quan sát lớn nhất (+2,36 điểm phần trăm), với khoảng 95% theo từng mức từ −0,68 đến +5,75 điểm phần trăm. Đây là kết quả thăm dò. Tập độc lập có 63 câu và hai seed, nên kết luận thống kê còn nhạy với kết quả của một vài câu.

Chạy lại trên CPU với cùng snapshot và cấu hình mất 82,4 giây. Cả 151.200 dòng kết quả và số liệu của 12 ô phương pháp–quỹ khớp với lần chấm đầu tiên. [Nhật ký đánh giá](test-log.md)

## Tệp tái lập

- Cấu hình khóa `80bf27b89138`. [Tệp cấu hình](../configs/locked/p3_branch_priority_independent_2_seeds.yaml)
- Bản dữ liệu nguồn `6409bda978892e63af0216d0fe34f589ec00a72f`. Snapshot log hai seed có SHA-256 `afdd43245765de620c3b41f1f8413d585e5cad37877a36d80b09a084d21db7d2`.
- Kết quả từng câu trong `runs/20261207-095018_eval-test-p3_branch_priority_independent_2_seeds_80bf27b89138/`. Bảng tổng hợp, khoảng ghép cặp và thông tin chọn seed trong `runs/p3-independent-20261206/`.

## Kết quả đầy đủ với tám seed

Đã xác minh đủ 504 lượt giải và 40.653 điểm ghi. Hai phương pháp dùng cùng 63 câu với đủ tám seed, 200 lần rút ghép cặp tại mỗi mức và cùng hạn mức mỗi câu. Tất cả các lô đều nằm trong quỹ.

| Quỹ | Độ chính xác DEER | Độ chính xác Phương pháp thích ứng | Chênh lệch (điểm %) | Token DEER | Token Phương pháp thích ứng |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20% | 14,20% | 14,91% | +0,71 | 212.947 | 212.974 |
| 30% | 18,98% | 19,21% | +0,24 | 319.529 | 319.552 |
| 40% | 22,68% | 23,25% | +0,57 | 426.103 | 426.136 |
| 50% | 24,39% | 24,37% | −0,02 | 532.686 | 532.720 |
| 70% | 26,01% | 26,08% | +0,07 | 733.365 | 733.348 |
| 100% | 26,26% | 26,26% | 0,00 | 773.887 | 773.887 |

Lượng token là trung bình mỗi lô, làm tròn đến đơn vị.
Ở mức chính 40%, chênh lệch là +0,57 điểm phần trăm. Khoảng ghép cặp 95% từ +0,10 đến +1,20 điểm phần trăm. Phép thử xác nhận lợi thế ở quỹ 40% trên tập toán độc lập này.

Đã thu hồi máy GPU. Chi phí Vast phát sinh cho lượt ghi tiếp là 1,7663 USD.

- Cấu hình khóa `b27bf870b3a3`. [Tệp cấu hình](../configs/locked/p3_branch_priority_independent.yaml)
- Thư mục kết quả từng câu `/workspace/ttalloc/runs/20261207-190619_eval-test-p3_branch_priority_independent_b27bf870b3a3`.
- Phiên bản kho dữ liệu nguồn `f30db651c50ce83f3a79db0ff9e18b01a34603d4`. Mã băm snapshot dữ liệu `2c856b860dc122bf15d5d979546d2619d86c64f1cae9272cb0582f2c656a5bc8`.
