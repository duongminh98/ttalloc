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

## So sánh trên đủ sáu mức quỹ

Mở rộng cùng bộ ước lượng có điều kiện lên cả sáu mức ngân sách. Dùng lại kết quả bộ ước lượng ở bốn mức đầu và chạy bổ sung ở 70% và 100%. Đối chứng ngẫu nhiên có năm lần xếp hạng trên mỗi lượt rút tại từng mức. Các phương án dùng cùng 400 câu xác thực, cùng 200 lượt rút và cùng seed. Bộ ước lượng được nạp lại từ đúng ba mô hình đã huấn luyện để dự đoán đáp án hiện tại, khả năng sửa sai và nguy cơ làm hỏng đáp án.

| Quỹ | DEER | Chọn ngẫu nhiên | Bộ ước lượng có điều kiện | Phân bổ độc lập cấu hình P3 | Token bản có điều kiện trên 400 câu |
|---|---:|---:|---:|---:|---:|
| 20% | 67,59% | 64,96% | 66,45% | 65,42% | 387.660 |
| 30% | 77,44% | 77,27% | 78,26% | 76,64% | 581.587 |
| 40% | 81,21% | 81,18% | 81,18% | 79,98% | 775.537 |
| 50% | 82,68% | 82,72% | 82,70% | 81,87% | 969.455 |
| 70% | 83,15% | 83,15% | 83,15% | 85,44% | 1.114.601 |
| 100% | 83,15% | 83,15% | 83,15% | 85,86% | 1.114.601 |

Ở quỹ 20–50%, lượng token trung bình thực dùng giữa các phương án gần như bằng nhau. Tại quỹ 30%, bản có điều kiện hơn ngẫu nhiên 0,99 điểm phần trăm, khoảng hiệu chỉnh từ +0,33 đến +1,74. So với DEER, chênh lệch +0,82 điểm có khoảng hiệu chỉnh từ −0,02 đến +1,71. Tại quỹ 20%, chênh lệch so với ngẫu nhiên là +1,49 điểm và khoảng hiệu chỉnh cho lưới đầy đủ từ −0,07 đến +3,13. Khoảng này rộng hơn lần so sánh hai mức quỹ do số phép đối chiếu tăng. Tại 40% và 50%, kết quả của DEER, xếp hạng ngẫu nhiên và bộ ước lượng gần bằng nhau.

Ở quỹ 70% và 100%, không có vòng nào thiếu quỹ để kích hoạt xếp hạng. Ba phương án giữ quy tắc dừng của DEER có cùng kết quả từng câu và cùng lượng token. Phương pháp phân bổ độc lập dùng 1.357.230 token ở quỹ 70% và 1.473.551 ở quỹ 100%, nhiều hơn 21,8% và 32,2% so với DEER. Mức đúng cao hơn của phương án độc lập tại hai mức này đi kèm lượng token thực dùng cao hơn.

Kết quả lưu ở `runs/p3-val-conditional-full-grid-20261205/`. Chạy `full_grid.py` để tái tạo phần bổ sung với `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`. Phép thử thực hiện thêm 400 lượt của bộ ước lượng và 4.000 lượt ngẫu nhiên, toàn bộ trên tập xác thực.

## Thử huấn luyện trực tiếp theo cặp

Huấn luyện LightGBM với mục tiêu xếp hạng theo cặp. Các trạng thái được ghép theo điều kiện quỹ đã ghi và cùng yêu cầu cấp 1.024 token. Nhãn ưu tiên sai thành đúng trước, giữ nguyên kết quả kế tiếp, và đúng thành sai cuối cùng. Dữ liệu cũ chưa lưu ID vòng, nên nhóm được dựng từ mức quỹ, cách phát lại, độ dài yêu cầu và hai thống kê quỹ khả dụng. Dùng 50.106 bản ghi thuộc 680 nhóm có nhãn khác nhau. Việc chọn số cây tách theo ID câu trong tập huấn luyện. Đánh giá trên 400 câu xác thực với 200 lượt rút mỗi mức quỹ, dùng cùng cách cấp đoạn.

| Quỹ | Xếp ngẫu nhiên | Xếp hạng theo cặp | Bộ ước lượng có điều kiện | DEER |
|---|---:|---:|---:|---:|
| 20% | 64,96% | 65,90% | 66,45% | 67,59% |
| 30% | 77,27% | 77,94% | 78,26% | 77,44% |

Lượng token thực dùng gần như bằng nhau. So với mô hình có điều kiện, bản xếp hạng theo cặp giảm 0,54 điểm phần trăm ở 20% và 0,32 điểm ở 30%. Cả hai khoảng hiệu chỉnh ghép cặp chứa 0. Phép thử chưa cho thấy đổi mục tiêu học sang xếp hạng theo cặp cải thiện kết quả với nhãn hiện có.

Đối chiếu token của các seed trong cùng câu cho thấy 0 trong 13.739 trạng thái huấn luyện riêng biệt có lượt khác đi qua đúng tiền tố tại điểm quyết định rồi sinh tiếp theo một nhánh khác. Vì vậy các nhãn trong phép thử trên vẫn đến từ một lần sinh tiếp đã ghi cho mỗi tiền tố. Đã chuẩn bị 32 cặp gồm 64 tiền tố từ các câu huấn luyện riêng biệt, chọn sát ngưỡng dự trù cấp tiếp tại quỹ 20% theo điểm mô hình cũ. Kế hoạch thăm dò giữ nguyên từng tiền tố và lấy sáu lượt cho mỗi lựa chọn dừng ngay, sinh thêm tối đa 512 token và sinh thêm tối đa 1.024 token. Phần sinh tiếp tối đa 589.824 token suy luận trước chi phí trả lời. Việc chọn tiền tố, huấn luyện thử và đánh giá đều thực hiện trên CPU. Lượt lấy mẫu nhánh mới cần một runtime có GPU.

Mã, bảng ghép, mô hình thử và danh sách tiền tố cho pilot nằm ở `runs/p3-val-pairwise-20261205/`. Dùng `run.py` để tái lập phép huấn luyện và `prepare_prefixes.py` để tạo danh sách tiền tố với cùng thiết lập luồng như các phép thử trước.

## Pilot GPU sinh nhiều lượt từ cùng tiền tố

Hoàn thành 1.152 nhãn trên 64 tiền tố thuộc 32 cặp của tập huấn luyện. Mỗi tiền tố có sáu lượt dừng ngay, sáu nhánh tối đa 512 token và sáu nhánh tối đa 1.024 token. Sáu nhánh suy luận của mỗi phương án dùng sáu seed riêng. Đáp án khi dừng dùng cách chấm xác định giống quy trình hiện tại. Đã đối chiếu các khóa đầu vào, nhãn, giới hạn token và mã băm kế hoạch giữa máy GPU và Cloud.

| Phương án | Số lượt đúng | Độ chính xác | Tiền tố có cả lượt đúng lẫn sai | Token suy luận sinh thêm |
|---|---:|---:|---:|---:|
| Dừng ngay | 36/384 | 9,38% | 0/64 | 0 |
| Sinh thêm tối đa 512 token | 87/384 | 22,66% | 10/64 | 150.151 |
| Sinh thêm tối đa 1.024 token | 101/384 | 26,30% | 8/64 | 169.263 |

Ở đoạn 512 token có 52 lượt sai thành đúng và 1 lượt đúng thành sai so với trả lời ngay. Ở đoạn 1.024 token có 66 lượt sai thành đúng và 1 lượt đúng thành sai. Hai mức là trần cấp đoạn. Mốc chuyển ý có thể kết thúc đoạn sớm, nên trung vị phần sinh thêm của hai phương án lần lượt là 373,5 và 372,5 token.

Trong 32 cặp sát ngưỡng ưu tiên, ở mức 512 token, câu hiện được xếp trên có lợi ích thực nghiệm cao hơn trong 8 cặp, thấp hơn trong 4 cặp, và 20 cặp hòa. Ở mức 1.024 token, số tương ứng là 7, 6 và 19. Một lần sinh tiếp có thể tạo nhãn khác nhau cho cùng tiền tố. Ở pilot này, đa số tiền tố vẫn cho kết quả ổn định qua sáu lượt, gồm nhiều trường hợp chưa sửa được. Đây là tập tiền tố huấn luyện chọn có chủ đích, dùng để nghiên cứu nhãn và chưa dùng làm kết quả đánh giá với DEER.

Đầu ra đủ 1.152 dòng nằm trong `runs/pairwise_pilot/branches.parquet`, cùng bảng theo tiền tố và tóm tắt phân tích. Máy Vast 64217159 đã được thu hồi sau khi hoàn thành. Thời gian quan sát khoảng 36 phút và chi phí ghi nhận 0,084 USD, trong giới hạn được duyệt.

## So sánh huấn luyện bằng một lượt và sáu lượt

Giữ nguyên 64 tiền tố, 32 cặp, đặc trưng, bộ ước lượng gốc và quy tắc cấp đoạn. Học một hiệu chỉnh có điều chuẩn cho chênh lệch điểm giữa hai câu của mỗi cặp. Nhãn là mức thay đổi đúng hoặc sai khi dùng đoạn tối đa 1.024 token so với dừng ngay. Bản một lượt dùng nhãn ở lần lấy mẫu đầu tiên. Bản sáu lượt dùng chênh lệch tỷ lệ đúng trung bình qua sáu lần. Nhãn ở 8/64 tiền tố thay đổi khi dùng tỷ lệ đúng thay cho lượt đầu. Hiệu chỉnh chỉ áp dụng ở các quyết định có cùng độ dài yêu cầu với dữ liệu huấn luyện.

| Phương án trên 400 câu xác thực | Quỹ 20% | Quỹ 30% |
|---|---:|---:|
| DEER | 67,59% | 77,44% |
| Bộ ước lượng trước hiệu chỉnh | 66,45% | 78,26% |
| Hiệu chỉnh từ lượt đầu tiên | 66,54% | 78,26% |
| Hiệu chỉnh từ trung bình sáu lượt | 66,68% | 78,15% |

Với 200 lần rút ghép cặp và lượng token gần như bằng nhau ở mỗi mức, bản sáu lượt hơn bản một lượt 0,14 điểm phần trăm ở quỹ 20% và thấp hơn 0,11 điểm ở quỹ 30%. Hai khoảng chênh lệch hiệu chỉnh đều chứa 0.

Để kiểm tra ảnh hưởng của lần lấy mẫu đầu tiên, huấn luyện thêm năm bản một lượt, mỗi bản dùng một lượt khác của toàn bộ 64 tiền tố. Bản sáu lượt đạt 66,68% và 78,15%, còn trung bình của sáu bản một lượt là 66,62% và 78,11%. Chênh lệch lần lượt là +0,06 điểm phần trăm ở quỹ 20% và +0,04 điểm ở quỹ 30%. Khoảng ghép cặp theo câu, hiệu chỉnh cho hai mức quỹ, lần lượt là [−0,11; +0,23] và [−0,06; +0,14] điểm. Kết quả dùng 2.800 lượt xác thực mới, gồm 800 lượt của phép so chính và 2.000 lượt kiểm tra độ nhạy. Các phương án dùng gần như cùng lượng token và không lượt nào vượt trần.

Pilot xác nhận một số nhãn phụ thuộc lượt lấy mẫu. Với 32 cặp và cách hiệu chỉnh hiện tại, lợi ích của nhãn sáu lượt trong quyết định cấp token chưa đủ rõ. Phép thử dùng các nhánh tối đa 1.024 token, tương ứng với độ dài yêu cầu của các điểm dùng để học hiệu chỉnh. Kết quả trên tập xác thực chưa cho thấy ưu thế trước DEER ở quỹ 20%.

Mã và số liệu ở `runs/p3-val-one-vs-six-20261205/`. Chạy `compare_labels.py` để tái tạo phép so chính và `sensitivity.py` để kiểm tra từng lượt làm nhãn đơn, với `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`.

### Mở rộng so sánh nhãn một lượt và sáu lượt lên đủ sáu mức quỹ

Dùng lại các lượt ở quỹ 20% và 30%, rồi chấm đủ bảy bản ở quỹ 40%, 50%, 70% và 100%. Sáu bản một lượt giữ đúng công thức học và lần lấy mẫu tương ứng. Bản sáu lượt dùng đúng hệ số của phép thử trước. Mỗi phương án dùng chung 400 câu xác thực, 200 lượt rút và cùng trần ngân sách ở mỗi mức. Điểm của nhóm một lượt là trung bình qua sáu bản, tính ghép theo câu và lượt rút.

| Quỹ | DEER | Hiệu chỉnh từ một lượt, trung bình sáu bản | Hiệu chỉnh từ sáu lượt | Token thực dùng của bản sáu lượt trên 400 câu |
|---|---:|---:|---:|---:|
| 20% | 67,59% | 66,62% | 66,68% | 387.666 |
| 30% | 77,44% | 78,11% | 78,15% | 581.601 |
| 40% | 81,21% | 81,22% | 81,25% | 775.519 |
| 50% | 82,68% | 82,72% | 82,71% | 969.419 |
| 70% | 83,15% | 83,15% | 83,15% | 1.114.601 |
| 100% | 83,15% | 83,15% | 83,15% | 1.114.601 |

Lượng token giữa các phương án gần như bằng nhau tại từng mức. Trong quỹ 20–50%, chênh lệch giữa bản sáu lượt và trung bình bản một lượt nằm từ −0,01 đến +0,06 điểm phần trăm. Các khoảng hiệu chỉnh ghép cặp đều chứa 0. Tại 70% và 100%, quỹ đủ cho các đoạn DEER yêu cầu nên không dùng điểm hiệu chỉnh. Các bản trùng từng đáp án đúng/sai và số token ở hai mức này.

Bản sáu lượt có số đúng quan sát cao hơn DEER 0,71 điểm ở quỹ 30%, với khoảng hiệu chỉnh từ −0,12 đến +1,56 điểm. Bản này vẫn thấp hơn DEER 0,91 điểm ở quỹ 20%. Kết quả đủ sáu mức chưa cho thấy nhãn lặp giúp cải thiện phân bổ rõ rệt trong phạm vi 32 cặp.

Kết quả tại `runs/p3-val-one-vs-six-20261205/full/` gồm 5.600 lượt bổ sung và 2.800 lượt dùng lại. Chạy `full_grid.py` để tái lập hoặc thêm `--summarize-existing` để chỉ tổng hợp từ tệp lượt đã ghi.
