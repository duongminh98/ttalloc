# Dự đoán khả năng sửa đáp án ở đoạn suy luận tiếp theo

Thí nghiệm tập trung vào các vòng mà tổng token được yêu cầu vượt phần quỹ khả dụng. Cả hai biến thể giữ quyết định dừng của DEER và thay điểm ưu tiên khi cần chọn câu để cấp tiếp. Hai biến thể nhận đặc trưng của phần lời giải đã sinh, độ dài đoạn đang được yêu cầu và tình trạng quỹ của vòng. Độ dài yêu cầu có thể được bộ bảo vệ rút ngắn lúc cấp thực tế.

- **Học trực tiếp chuyển trạng thái.** Ước lượng xác suất từ sai thành đúng và từ đúng thành sai sau đoạn dự kiến. Điểm ưu tiên là hiệu hai xác suất chia cho số token được yêu cầu.
- **Học khả năng sửa sai có điều kiện.** Ước lượng riêng xác suất đúng khi dừng, xác suất sửa được nếu đang sai và xác suất làm hỏng đáp án nếu đang đúng. Ghép các dự đoán thành lợi ích ròng bằng \(P(\text{sai hiện tại})P(\text{sửa}\mid\text{sai})-P(\text{đúng hiện tại})P(\text{hỏng}\mid\text{đúng})\). Khi chạy mô phỏng chính sách, đúng hoặc sai hiện tại là dự đoán, vì nhãn thật chỉ dùng để huấn luyện và chấm kết quả.

Nhãn hành động dùng độ dài yêu cầu tại đúng trạng thái đã gặp trong lô huấn luyện. Thu trạng thái từ hai cách chạy, DEER và bản ưu tiên đã huấn luyện ở lượt trước. Mẫu huấn luyện lấy từ các câu đã ghi ở tập huấn luyện và được chuẩn hóa trọng số theo câu. Đánh giá chính sách dùng tập xác thực 400 câu, cùng câu, seed và trần quỹ cho tất cả đối chứng. Không chọn cấu hình trên tập kiểm tra.

## Kết quả của hai cách học

Dữ liệu gồm 51.340 bản ghi trạng thái và quỹ từ 692 câu huấn luyện, thu qua 144 lượt mô phỏng. Có 5.820 nhãn sai thành đúng và 1.065 nhãn đúng thành sai. Một trạng thái có thể xuất hiện ở nhiều điều kiện quỹ. Đánh giá chính gồm 200 lượt rút ghép cặp cho mỗi phương án ở mỗi mức quỹ.

| Phương án | Quỹ 20% | Quỹ 30% | Quỹ 40% | Quỹ 50% |
|---|---:|---:|---:|---:|
| DEER | 67,59% | 77,44% | 81,21% | 82,68% |
| Giữ DEER, xếp hạng bằng bộ dự đoán đã lưu | 65,80% | 78,09% | 81,31% | 82,70% |
| Dùng trực tiếp xác suất chuyển trạng thái | 66,10% | 78,18% | 81,36% | 82,69% |
| Dùng dự đoán có điều kiện | 66,45% | 78,26% | 81,18% | 82,70% |

Ở quỹ 30%, bản có điều kiện tăng 0,82 điểm phần trăm so với DEER. Trung bình trên một lô 400 câu, có 7,26 câu chuyển từ DEER sai sang phương pháp mới đúng và 3,98 câu đổi theo chiều ngược lại. Token thực dùng trung bình là 581.587 so với 581.570. Lấy mẫu lại 250.000 lần theo câu, khoảng hiệu chỉnh cho 24 phép so sánh là từ −0,04 đến +1,76 điểm phần trăm. Kết quả xác thực tạo ra một ứng viên cho kiểm tra độc lập.

## Khả năng xếp hạng câu đang sai

Xem riêng các trạng thái mà DEER muốn cấp tiếp ở những vòng thiếu quỹ. Trên các trường hợp có đáp án dừng sai, kiểm tra xem điểm cao có đi cùng khả năng sửa được sau đoạn yêu cầu hay không. Mỗi câu, seed, điểm dừng và lượng token yêu cầu chỉ được tính một lần.

| Quỹ | Số trạng thái sai | Điểm thiếu tự tin | Điểm sai thành đúng của mô hình trực tiếp | Xác suất sửa nếu biết đáp án đang sai |
|---|---:|---:|---:|---:|
| 20% | 3.256 | 0,387 | 0,565 | 0,636 |
| 30% | 2.594 | 0,412 | 0,602 | 0,628 |

Các chỉ số là AUROC. Mô hình sửa sai nhận ra một phần tín hiệu trên nhóm đã biết đang sai. Khi triển khai, hệ thống phải suy ra câu nào đang sai và cân nhắc nguy cơ làm hỏng các câu đang đúng. Khác biệt giữa phép xếp hạng có điều kiện và kết quả toàn lô phản ánh hai việc phải giải quyết cùng lúc.

## Thử dùng riêng tín hiệu sửa sai

Chạy thêm hai cách tính điểm trên cùng trạng thái và cấu hình. Cách thứ nhất xếp hạng chỉ theo xác suất sửa nếu đáp án đang sai. Cách thứ hai giảm mức phạt lên các câu được dự đoán đang đúng, bằng cách thay \(P(\text{sai})\) bằng căn bậc hai của xác suất đó trong phần lợi ích kỳ vọng. Cách thứ hai vẫn trừ rủi ro làm hỏng câu đúng.

| Phương án | Quỹ 20% | Quỹ 30% | Quỹ 40% | Quỹ 50% |
|---|---:|---:|---:|---:|
| DEER | 67,59% | 77,44% | 81,21% | 82,68% |
| Điểm có điều kiện đầy đủ | 66,45% | 78,26% | 81,18% | 82,70% |
| Chỉ dùng khả năng sửa sai | 65,35% | 77,85% | 81,27% | 82,67% |
| Giảm mức phạt theo độ chắc chắn hiện tại | 66,86% | 78,08% | 81,19% | 82,70% |

Cả hai cách mới vẫn thấp hơn DEER ở quỹ 20%. Việc chỉ xếp theo khả năng sửa khi đã sai làm giảm 1,10 điểm so với mô hình có điều kiện đầy đủ ở mức này. Kết quả cho thấy cần giữ dự đoán về đáp án hiện tại và tác hại của việc sinh tiếp khi đưa điểm sửa sai vào quyết định. Phương án có điều kiện đầy đủ ở quỹ 30% là kết quả quan sát cao nhất so với DEER trong lần thử. Chênh lệch cần xác nhận trên dữ liệu chưa dùng để thăm dò.

Các thí nghiệm chạy 3.200 lượt xác thực để so phương án, thêm 64 lượt ghi trạng thái và đối chiếu đúng từng câu với DEER. Không lượt nào vượt quỹ. Có hai lần hết hạn so sánh biểu thức khi thu đặc trưng mô phỏng ở tập huấn luyện. Nhãn đúng/sai dùng để học và chấm là nhãn đã ghi cùng chuỗi.

Mã và đầu ra nằm trong `runs/p3-val-next-segment-20261205/`. Chạy `study.py` để huấn luyện và đánh giá, rồi `rescue_replay.py` để thử các điểm ưu tiên bổ sung. Hai lệnh dùng `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`. Tệp `means.csv`, `comparisons.csv` và `ranking.csv` ghi kết quả và phép so ghép. Các bộ ước lượng nằm trong `models/`.

## Đối chứng xếp hạng ngẫu nhiên

Giữ quy tắc dừng của DEER và cách bộ bảo vệ cấp đoạn giống phương án có bộ ước lượng. Khi thiếu quỹ, thay điểm ưu tiên bằng thứ tự ngẫu nhiên. Mỗi trong 200 lượt rút được phát lại với 5 lần xếp hạng ngẫu nhiên. Hai mức quỹ tạo thành 2.000 lần phát lại trên tập xác thực. Cả hai mức đều có 400 câu trong mỗi lần rút với cùng seed và trần token. Kết quả ngẫu nhiên được lấy trung bình theo từng câu và lượt rút trước khi tính chênh lệch ghép cặp.

| Quỹ | Xếp hạng ngẫu nhiên | Bộ ước lượng có điều kiện | DEER | Hơn ngẫu nhiên, điểm phần trăm |
|---|---:|---:|---:|---:|
| 20% | 64,96% | 66,45% | 67,59% | +1,49 |
| 30% | 77,27% | 78,26% | 77,44% | +0,99 |

Lượng token thực dùng chênh dưới 0,01% giữa các phương án trong bảng ở từng mức. Khoảng ghép cặp theo câu được hiệu chỉnh cho tám phép so sánh trong lần này. Bộ có điều kiện hơn ngẫu nhiên từ +0,07 đến +2,99 điểm phần trăm ở quỹ 20% và từ +0,37 đến +1,66 điểm ở quỹ 30%. Kết quả này xác nhận điểm của bộ ước lượng có tín hiệu trong cùng quy tắc cấp đoạn trên tập xác thực. Khi quỹ 20%, tín hiệu đó chưa đủ mạnh để vượt cách chia quỹ của DEER.

Mã và đầu ra ở `runs/p3-val-random-priority-20261205/`. Lệnh phát lại là `.venv/bin/python runs/p3-val-random-priority-20261205/replay_random.py` với `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`.
