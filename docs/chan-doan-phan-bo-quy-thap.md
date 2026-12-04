# Chẩn đoán và cải tiến quyết định cấp token ở quỹ thấp

Các phép thử dùng tập xác thực 400 câu, cùng 200 lượt rút và seed ở từng mức quỹ. Chương trình sử dụng bộ bảo vệ và cách đếm token hiện có. Độ dài yêu cầu cho đoạn đầu, ngưỡng sàn, trần mỗi câu và cách chấm đáp án được giữ theo phép thử trước. Cấu hình đang dùng trong đánh giá chính được phát lại để kiểm tra lý do dừng. Cả 160.000 kết quả từng câu ở quỹ 20% và 30% trùng với kết quả đã lưu, gồm đáp án đúng/sai, điểm dừng và lượng token.

## Lý do dừng ở những cặp bị mất điểm

Chỉ tính các cặp mà phương pháp phân bổ thích ứng dùng ít token suy luận hơn DEER, trả lời sai, và DEER trả lời đúng. Một câu có thể xuất hiện ở nhiều lượt rút. Chương trình ghi vòng, phần quỹ khả dụng, điểm ưu tiên, ngưỡng ưu tiên, xác suất dự đoán khi dừng và sau khi tiếp tục, cùng kết quả phát lại một đoạn.

| Trần quỹ | Số cặp mất điểm | Điểm dưới ngưỡng ưu tiên của vòng | Đã được chọn nhưng bộ bảo vệ thiếu quỹ cấp đoạn | Có thể đúng sau một đoạn tối đa 512 token |
|---|---:|---:|---:|---:|
| 20% | 4.902 | 4.685 (95,6%) | 217 (4,4%) | 4.444 |
| 30% | 2.045 | 1.791 (87,6%) | 254 (12,4%) | 1.025 |

Ở quỹ 20%, phần lớn số cặp này nằm dưới ngưỡng ưu tiên do bộ điều khiển tính từ quỹ khả dụng của vòng. Diễn biến này cho biết bước ra quyết định nơi các câu bị loại. Nó vẫn có thể phản ánh sai số trong dự đoán lợi ích, độ dài mà bộ điều khiển dùng để tính ngưỡng, hoặc cả hai. Cột cuối chỉ đo kết quả nếu cấp thêm cho từng câu. Cấp thêm cho tất cả các câu đó cùng lúc đòi hỏi tính lại quỹ của lô.

## Kiểm tra dư địa nếu dự đoán đoạn tiếp theo chính xác hơn

Phép thử ưu tiên những đoạn đã ghi giúp đổi đáp án từ sai sang đúng và hạ ưu tiên những đoạn làm đổi đúng thành sai. Với các đoạn giữ nguyên kết quả, điểm xếp hạng vẫn đến từ bộ ước lượng. Quy tắc phân bổ, đoạn yêu cầu và cách tính quỹ giữ theo bản huấn luyện ứng với cùng độ dài. Bộ bảo vệ vẫn có thể rút ngắn đoạn thực cấp. Kết quả tương lai chỉ được dùng trong phép chẩn đoán mô phỏng.

| Quỹ | Đoạn | Bộ ước lượng đã lưu | Ưu tiên theo kết quả đã ghi | Chênh lệch |
|---|---:|---:|---:|---:|
| 20% | 512 | 67,63% | 74,18% | +6,56 điểm phần trăm |
| 20% | 1.024 | 65,14% | 74,48% | +9,34 điểm phần trăm |
| 30% | 512 | 75,65% | 80,63% | +4,98 điểm phần trăm |
| 30% | 1.024 | 76,95% | 81,74% | +4,79 điểm phần trăm |

Lượng token thực dùng của hai bên gần như bằng nhau ở từng phép so. Chênh lệch cho thấy điểm xếp hạng của đoạn tiếp theo còn dư địa cải thiện ngay cả khi dùng cùng quy tắc cấp token. Đây là đối chứng chẩn đoán dựa trên kết quả tương lai đã ghi.

## Thay đổi độ dài theo quỹ và lợi ích dự đoán

Hai cách chọn đoạn đều dùng các bộ dự đoán đã lưu cho đoạn 512 và 1.024 token. Cách thứ nhất chỉ cho phép đoạn dài khi quỹ còn đủ dự trù đoạn dài cho mọi câu đang hoạt động. Cách thứ hai cho phép xét đoạn dài khi còn đủ quỹ cho ít nhất một đoạn, chọn theo lợi ích trên mỗi token và dùng ngưỡng của cả vòng để quyết định.

| Phương án | 20% | 30% | 40% | 50% |
|---|---:|---:|---:|---:|
| DEER | 67,59% | 77,44% | 81,21% | 82,68% |
| Phân bổ thích ứng hiện tại | 65,42% | 76,64% | 79,98% | 81,87% |
| Dự đoán theo đoạn cố định 512 | 67,63% | 75,65% | 79,57% | 81,99% |
| Cho phép đoạn dài khi đủ dự trù cho cả lô | 67,63% | 75,65% | 79,55% | 81,42% |
| Xét cả hai độ dài nếu còn đủ cho một đoạn dài | 67,65% | 75,07% | 79,18% | 81,25% |

Ở từng mức quỹ, lượng token trung bình thực dùng của các phương án chênh dưới 0,01%. Hai cách đổi đoạn chưa cho lợi thế ổn định so với đoạn cố định 512. Cách dự trù cho cả lô chọn đoạn 512 ở cả hai mức quỹ thấp và cho kết quả giống hệt phương án cố định.

## Học lại trên các trạng thái gặp khi phân bổ ở quỹ thấp

Tạo các lô 400 câu từ tập huấn luyện, mô phỏng ở quỹ 20% và 30% với hai cấu hình dự đoán theo đoạn đã lưu và thu các trạng thái bộ điều khiển thực sự gặp. Tập huấn luyện mới gồm 13.052 trạng thái cho đoạn 512 token và 11.116 trạng thái cho đoạn 1.024 token từ 984 câu. Học riêng xác suất sai thành đúng và đúng thành sai tại cuối đoạn. Trọng số của mỗi câu được chuẩn hóa để các câu xuất hiện nhiều lần trong lô không lấn át các câu còn lại. Dự đoán dùng đặc trưng đã có tại thời điểm ra quyết định. Nhãn để khớp mô hình lấy từ tập huấn luyện, với ID câu hỏi tách khỏi tập xác thực.

| Phương án | 20% | 30% | 40% | 50% |
|---|---:|---:|---:|---:|
| DEER | 67,59% | 77,44% | 81,21% | 82,68% |
| Đoạn 512, bản đã lưu | 67,63% | 75,65% | 79,57% | 81,99% |
| Đoạn 512, học lại theo trạng thái quỹ thấp | 67,82% | 74,65% | 78,83% | 81,30% |
| Đoạn 1.024, bản đã lưu | 65,14% | 76,95% | 79,92% | 81,95% |
| Đoạn 1.024, học lại theo trạng thái quỹ thấp | 65,82% | 77,21% | 80,70% | 82,79% |

Bản học lại cho đoạn 1.024 tăng từ 0,26 đến 0,84 điểm phần trăm so với bản cũ cùng độ dài ở cả bốn mức. Các khoảng ghép cặp hiệu chỉnh theo câu còn chứa 0. Bản 512 đạt độ chính xác cao hơn ở quỹ 20% và thấp hơn bản cũ ở ba mức còn lại. Lượng token thực dùng giữa các phương án tại từng mức chênh dưới 0,02%. Bản 1.024 mới đạt xấp xỉ DEER ở quỹ 30% và 50% và còn thấp hơn ở 20%. Chưa có bằng chứng xác nhận lợi thế trước DEER.

Các phép thử trên tập xác thực gồm 2.800 lượt ghi lý do dừng, so tín hiệu từ kết quả đã ghi và chọn độ dài, cùng 1.600 lượt đánh giá sau khi huấn luyện lại. Có thêm 96 lượt phát lại trên tập huấn luyện để tạo dữ liệu. Kiểm tra thực hiện được với tập xác thực và cùng quy tắc tính token đã lưu. Chưa chọn cấu hình để chạy trên tập kiểm tra.

Mã mô phỏng và đầu ra ở `runs/p3-val-budget-diagnosis-20261205/`, gồm `stop-log.parquet`, `stop-reasons.csv`, `grants.csv`, bảng điểm và so sánh ghép. Mô hình mới và đầu ra phát lại nằm trong thư mục `refit/`. Tái lập bằng `.venv/bin/python runs/p3-val-budget-diagnosis-20261205/experiment.py` rồi `.venv/bin/python runs/p3-val-budget-diagnosis-20261205/refit/train_and_eval.py`, với `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`.
