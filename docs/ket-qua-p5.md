# P5. Đối chứng bổ sung và độ nhạy theo lô

P5 kiểm tra hai câu hỏi. Thứ nhất, các đối chứng bổ sung cho thấy điều gì về cách phân bổ token. Thứ hai, lợi thế của Phương pháp thích ứng thay đổi ra sao theo kích thước và thành phần lô. Lần này chạy trên CPU từ snapshot P3 đã ghi, gồm 560 câu và năm seed. Hai cấu hình dùng sáu mức quỹ, mỗi ô dùng 200 lần rút ghép cặp. Mọi phương pháp trong cùng một ô nhận cùng câu hỏi, cùng lượt giải đã ghi và cùng quỹ tổng.

| Ký hiệu | Cách phân bổ |
| --- | --- |
| B0 | Chia đều hạn mức theo câu, sinh đến khi tự kết thúc hoặc chạm hạn mức. |
| B1 | DEER với hạn mức chia đều. |
| B2 | DEER với hạn mức hiệu chỉnh theo lượng token sử dụng. |
| M1 | Bộ phân bổ theo giá token cố định. |
| M2 | Bộ phân bổ theo giá token thích ứng của P3. |
| M3 | Bộ phân bổ thích ứng dùng đường cong thực nghiệm từ các seed khác. |
| O1 | Cận trên biết trước đáp án và chọn điểm dừng rẻ nhất trong log. |
| Phương pháp thích ứng | Giữ quy tắc dừng của DEER và dùng bộ ước lượng để ưu tiên yêu cầu giải tiếp khi thiếu quỹ. |

Chọn tham số của B1 và M1 trên `val` với 50 cấu hình mỗi phương pháp. Hiệu chỉnh mức chi tiêu chỉ dùng số token. Cấu hình B2, M2, M3 và Phương pháp thích ứng được giữ theo các lần đánh giá P3 đã khóa. Tập toán độc lập AIME/HMMT dùng kết quả tám seed đã xác minh. [Thiết kế và phạm vi](decisions.md#adr-027-thiết-kế-lưới-p5-trên-log-toán-đã-ghi) · [AIME/HMMT](doi-chieu-p3-tren-tap-doc-lap.md#kết-quả-đầy-đủ-với-tám-seed)

## Đối chứng trên toàn bộ 560 câu

| Quỹ | B0 | B1 | B2 | M1 | M2 | M3 | O1 | Phương pháp thích ứng |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20% | 58,07% | 56,88% | 64,81% | 62,77% | 62,76% | 61,73% | 85,93% | 63,47% |
| 30% | 66,08% | 65,11% | 72,86% | 72,19% | 71,66% | 73,87% | 86,62% | 73,42% |
| 40% | 70,43% | 68,76% | 76,06% | 76,08% | 75,42% | 75,71% | 86,62% | 76,37% |
| 50% | 73,14% | 71,16% | 77,71% | 77,67% | 77,46% | 75,71% | 86,62% | 77,77% |
| 70% | 75,52% | 73,69% | 78,88% | 80,40% | 80,50% | 75,71% | 86,62% | 78,88% |
| 100% | 78,32% | 75,62% | 78,88% | 80,57% | 80,60% | 75,71% | 86,62% | 78,88% |

- Chia đều hạn mức khiến B0 và B1 dùng ít token hơn DEER đã hiệu chỉnh. Ở quỹ 40%, ba bản dùng trung bình lần lượt 1.082.209, 799.907 và 1.337.566 token. Chênh lệch độ chính xác đi cùng chênh lệch chi tiêu. [Bảng độ chính xác và token](reports/p5/e2-do-chinh-xac-va-token.csv)
- Ở quỹ 40%, Phương pháp thích ứng đạt 76,37%, giá cố định đạt 76,08% và DEER đạt 76,06%. Lượng token giữa ba bản chênh dưới 72 token trung bình mỗi lô. Ở quỹ 70%, giá cố định cao hơn DEER 1,52 điểm phần trăm và dùng thêm khoảng 12,8% token. [Bảng phân rã ghép cặp](reports/p5/e3-phan-ra-ghep-cap.csv)
- Cận trên O1 đạt 86,62% từ quỹ 30%. Ở quỹ 40%, nó cao hơn Phương pháp thích ứng 10,25 điểm phần trăm nhờ biết trước đáp án ở mọi điểm đã ghi. Khoảng cách này đo dư địa trong dữ liệu của phép mô phỏng.

Đã xác minh 9.600 lô phương pháp nằm trong quỹ. Các kết quả B2, M2, M3 và Phương pháp thích ứng khớp từng dòng với các lần chấm P3 trước, tổng cộng 2.688.000 dòng đối chiếu. Đây là đánh giá mở rộng trên cùng tập P3. [Cấu hình khóa](../configs/locked/p5_e2_mathematics_baselines.yaml)

### Phân rã ở quỹ 40%

Chênh lệch lấy phương pháp sau trừ phương pháp trước. Khoảng 95% ghép cặp ở đây mô tả từng so sánh.

| Thay đổi | Chênh lệch độ chính xác | Khoảng 95% (điểm %) |
| --- | ---: | ---: |
| DEER hạn mức đều → DEER hiệu chỉnh | +7,30 điểm % | +5,71 đến +8,96 |
| DEER hiệu chỉnh → giá cố định | +0,03 điểm % | −0,80 đến +0,76 |
| Giá cố định → giá thích ứng | −0,66 điểm % | −1,48 đến +0,21 |
| Giá thích ứng → đường cong thực nghiệm | +0,29 điểm % | −0,79 đến +1,43 |
| Đường cong thực nghiệm → cận trên biết trước | +10,90 điểm % | +9,29 đến +12,48 |

Ở quỹ này, mức nhảy rõ rệt giữa các phương pháp có thể vận hành xuất hiện khi DEER được dùng thêm phần quỹ mà hạn mức chia đều bỏ lại. Đổi từ giá cố định sang giá thích ứng gần như giữ nguyên lượng token và chưa cho thấy lợi thế về độ chính xác. [Phân rã ở cả sáu mức quỹ](reports/p5/e3-phan-ra-ghep-cap.csv)

## Độ nhạy theo lô

Bảng dưới ghi chênh lệch độ chính xác của Phương pháp thích ứng so với DEER, tính bằng điểm phần trăm. Phép ghép cặp lấy trung bình chênh lệch của mỗi câu qua các lần câu đó xuất hiện, rồi tính trung bình theo câu. Vì tần suất các câu có thể khác nhau giữa các lô rút ngẫu nhiên, chênh lệch ghép cặp có thể hơi khác hiệu của hai tỷ lệ đúng trung bình.

| Lô | 20% | 30% | 40% | 50% | 70% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 câu | −1,46 | +0,68 | +0,34 | +0,01 | +0,02 | 0,00 |
| 128 câu | −1,54 | +0,23 | +0,32 | +0,05 | 0,00 | 0,00 |
| 500 câu | −1,50 | +0,45 | +0,29 | +0,02 | 0,00 | 0,00 |
| Cân bằng, 100 câu | −3,29 | +0,09 | +0,39 | +0,04 | +0,01 | 0,00 |
| Thiên về dễ, 100 câu | — | −1,91 | +0,44 | +0,09 | 0,00 | 0,00 |
| Thiên về khó, 100 câu | −3,02 | +0,26 | +0,19 | +0,04 | 0,00 | 0,00 |
| Chữ U, 100 câu | −3,47 | +0,38 | +0,34 | 0,00 | +0,01 | 0,00 |
| MATH-500 + AIME, 160 câu | +0,40 | +0,25 | +0,02 | +0,03 | +0,03 | 0,00 |

Khoảng tin cậy dùng 30.000 mẫu bootstrap theo câu hỏi và hiệu chỉnh Bonferroni qua 47 ô đã chấm để có mức tin cậy đồng thời 95%.
Có 5 ô có khoảng hiệu chỉnh nằm hoàn toàn về một phía của 0.

- 128 câu, quỹ 40%, chênh +0,32 điểm phần trăm. Khoảng hiệu chỉnh từ +0,04 đến +0,64 điểm phần trăm.
- Cân bằng, 100 câu, quỹ 20%, chênh −3,29 điểm phần trăm. Khoảng hiệu chỉnh từ −5,71 đến −1,00 điểm phần trăm.
- Cân bằng, 100 câu, quỹ 40%, chênh +0,39 điểm phần trăm. Khoảng hiệu chỉnh từ +0,07 đến +0,80 điểm phần trăm.
- Thiên về khó, 100 câu, quỹ 20%, chênh −3,02 điểm phần trăm. Khoảng hiệu chỉnh từ −5,26 đến −0,76 điểm phần trăm.
- Chữ U, 100 câu, quỹ 20%, chênh −3,47 điểm phần trăm. Khoảng hiệu chỉnh từ −6,07 đến −0,82 điểm phần trăm.

Ở lô thiên về câu dễ và quỹ 20%, 45/200 lần rút thiếu quỹ dự trữ tối thiểu. Theo cấu hình đã khóa, toàn bộ ô này được bỏ qua cho cả hai phương pháp. Đã kiểm tra cả 18.800 lô phương pháp được chấm đều nằm trong quỹ. [Chi tiết thiếu quỹ](reports/p5/e6-cac-o-khong-du-quy.csv)

Ở quỹ 40%, chênh lệch quan sát đều dương trên tám loại lô, với hai ô có khoảng hiệu chỉnh nằm trên 0. Ở quỹ 20%, Phương pháp thích ứng thấp hơn DEER rõ nhất ở lô cân bằng, lô thiên về câu khó và lô chữ U. Hướng chênh lệch phụ thuộc vào quỹ và thành phần lô.

Các kết quả E6 dùng lại tập P3. Bằng chứng trên tập độc lập AIME/HMMT vẫn là mức tăng +0,57 điểm phần trăm ở quỹ 40%, với khoảng 95% từ +0,10 đến +1,20. [Kết quả tập độc lập](doi-chieu-p3-tren-tap-doc-lap.md#kết-quả-đầy-đủ-với-tám-seed)

[Độ chính xác, số token và khoảng ghép cặp cho từng ô](reports/p5/e6-kich-thuoc-va-thanh-phan-lo.csv)

## Tái lập

- E2/E3 dùng cấu hình khóa `208405e8ca06`. [Cấu hình](../configs/locked/p5_e2_mathematics_baselines.yaml)
- E6 dùng cấu hình khóa `058a416cc65e`. [Cấu hình](../configs/locked/p5_e6_mathematics_batches.yaml)
- Run E2 `20261208-082224_eval-test-p5_e2_mathematics_baselines_208405e8ca06` và run E6 `20261208-083836_eval-test-p5_e6_mathematics_batches_058a416cc65e`. [Nhật ký đánh giá](test-log.md)
