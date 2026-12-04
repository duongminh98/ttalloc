# Đối chiếu bộ ước lượng với DEER khi quỹ không đủ cấp đoạn

## Kiểm tra khả năng nhận biết câu có thể sửa được

Từ lần phát lại cấu hình phân bổ thích ứng trên tập xác thực, lấy các trạng thái bị dừng vì điểm ưu tiên thấp hơn ngưỡng của vòng. Gộp các lần xuất hiện lặp theo câu, seed và điểm dừng. Chấm xem kết quả có chuyển từ sai thành đúng sau một đoạn đã ghi tối đa 512 token. Quan sát riêng các trạng thái có đáp án sai tại thời điểm dừng để tách khả năng nhận ra một đáp án có nguy cơ sai khỏi khả năng nhận ra câu sai nào có thể sửa được.

| Quỹ | Trạng thái dưới ngưỡng và đang trả lời sai | Có thể sửa trong một đoạn | AUROC của điểm ưu tiên để nhận ra câu có thể sửa |
|---|---:|---:|---:|
| 20% | 1.569 | 320 | 0,530 |
| 30% | 1.260 | 146 | 0,379 |

Nếu tính cả trạng thái có đáp án đúng tại điểm dừng, AUROC của cùng điểm ưu tiên lần lượt là 0,699 và 0,638. Khi chỉ xét các trạng thái đang sai, khả năng nhận ra câu nào sửa được suy giảm rõ. Phép phân tích này chỉ mô tả các trạng thái mà chính sách hiện tại đã loại. Nó chưa xác định chất lượng dự đoán trên mọi trạng thái hay giới hạn của một bộ ước lượng khác.

## Giữ quy tắc dừng của DEER và chỉ thay cách ưu tiên khi thiếu quỹ

Các biến thể dùng cùng ngưỡng tự tin và hạn mức mỗi câu của DEER đã hiệu chỉnh, cùng lô, seed, trần token và cách chấm ở tất cả các mức. Khi quỹ khả dụng đủ cho toàn bộ yêu cầu của vòng, chạy theo DEER. Khi không đủ, bộ bảo vệ xếp các câu mà DEER vẫn muốn giải tiếp theo một trong các tín hiệu sau.

- Độ thiếu tự tin của đáp án thử hiện tại.
- Lợi ích trên mỗi token dự đoán bởi hai bộ ước lượng đã học lại cho đoạn 512 và 1.024. Với các hạn mức ở giữa, nội suy lợi ích theo độ dài trước khi chia cho chi phí đoạn.
- Tổng thứ hạng của hai tín hiệu trên.
- Kết quả thực nghiệm ở đoạn yêu cầu, dùng để chẩn đoán. Bộ bảo vệ vẫn có thể rút ngắn đoạn. Phép thử này đọc nhãn tương lai từ lời giải đã ghi.

Ba cách đầu không đọc nhãn tương lai. Biến thể ưu tiên theo độ tự tin và biến thể có bộ ước lượng dùng cùng cách cấp tuần tự của bộ bảo vệ. So sánh hai biến thể này giúp tách phần đóng góp của tín hiệu dự đoán khỏi tác động của việc đổi thứ tự cấp đoạn.

| Phương án | Quỹ 20% | Quỹ 30% | Quỹ 40% | Quỹ 50% |
|---|---:|---:|---:|---:|
| DEER | 67,59% | 77,44% | 81,21% | 82,68% |
| Ưu tiên theo độ thiếu tự tin | 64,08% | 76,79% | 80,89% | 82,70% |
| Ưu tiên bằng bộ ước lượng | 65,80% | 78,09% | 81,31% | 82,70% |
| Kết hợp thứ hạng hai tín hiệu | 65,90% | 77,69% | 81,05% | 82,71% |
| Ưu tiên biết trước kết quả đoạn | 73,27% | 80,05% | 82,17% | 82,87% |

Trong từng mức quỹ, chênh lệch lượng token trung bình giữa các phương án dưới 0,01%. Phép phát lại đối chiếu 12.800 kết quả từng câu của DEER, gồm cả điểm dừng và lượng token, với lần chạy đã lưu.

Ở quỹ 30%, bản ưu tiên bằng bộ ước lượng hơn DEER 0,65 điểm phần trăm, với khoảng ghép cặp hiệu chỉnh từ −0,32 đến +1,75. Bản này hơn biến thể ưu tiên theo độ thiếu tự tin 1,30 điểm, khoảng từ +0,35 đến +2,43. Tín hiệu học được có ích khi giữ cùng quy tắc cấp đoạn, nhưng lợi thế so với DEER chưa được xác nhận.

Ở quỹ 20%, bản ưu tiên bằng bộ ước lượng mất ròng 22,08 câu đúng ở nhóm dùng ít token hơn DEER và lấy lại 14,91 câu ở nhóm dùng nhiều token hơn, trung bình trên 400 câu. Khi ưu tiên các đoạn dựa trên kết quả đã ghi, độ chính xác hơn DEER 5,68 điểm phần trăm. Có dư địa cải thiện ở cùng lượng token, nhưng tín hiệu hiện tại chưa đủ mạnh để bù số đáp án mất do tập trung quỹ vào ít câu hơn.

## Thử giữ phần cấp cơ bản của DEER và chuyển một phần nhỏ token

Phép thử mới lấy hạn mức mà bộ bảo vệ sẽ cấp cho từng câu theo DEER. Trong số câu đã được cấp đoạn, chỉ chuyển 128 token giữa hai câu khi dự đoán lợi ích ở câu nhận lớn hơn lợi ích bị mất ở câu cho. Giữ nguyên số câu có đoạn ở vòng đó, tổng hạn mức token và giới hạn của từng câu. Thử giới hạn chuyển 10% và 25% số câu đang được cấp, cùng phép chẩn đoán biết trước điểm chấm với giới hạn 25%.

| Phương án | Quỹ 20% | Quỹ 30% | Quỹ 40% | Quỹ 50% |
|---|---:|---:|---:|---:|
| DEER | 67,59% | 77,44% | 81,21% | 82,68% |
| Chuyển đoạn nhỏ, giới hạn 10% | 67,60% | 77,46% | 81,21% | 82,69% |
| Chuyển đoạn nhỏ, giới hạn 25% | 67,61% | 77,50% | 81,23% | 82,68% |
| Chuyển đoạn nhỏ biết trước điểm chấm | 67,73% | 77,50% | 81,25% | 82,69% |

Bản dùng dự đoán cải thiện tối đa 0,06 điểm phần trăm và các khoảng hiệu chỉnh đều chứa 0. Ở quỹ 20%, ngay cả khi biết trước điểm chấm, giới hạn can thiệp 128 token chỉ tăng 0,14 điểm. Can thiệp nhỏ giữ được kết quả của DEER nhưng có ít dư địa tại các vị trí mà phép thử cho phép dịch chuyển hạn mức. Với quyền ưu tiên cả đoạn, dư địa chẩn đoán cao hơn 5,68 điểm ở cùng mức quỹ, đi kèm rủi ro dừng sớm nhiều câu khi dùng dự đoán thực tế.

## Kết luận

Phương pháp học được thêm tín hiệu có ích so với chỉ xếp hạng theo độ thiếu tự tin. Trên các trạng thái sai bị loại ở quỹ thấp, mô hình vẫn khó nhận ra câu nào sẽ đúng nếu cho giải thêm. Xếp lại toàn bộ yêu cầu có thể làm mất nhiều đáp án từng đúng với cách chia của DEER. Chuyển từng đoạn nhỏ bảo toàn được kết quả, nhưng lợi ích quan sát còn rất thấp. Kết quả xác thực chưa đủ để khẳng định vượt DEER ở cùng lượng token. Phép thử biết trước tương lai cho thấy việc phân bổ vẫn có dư địa cải thiện trên các chuỗi đã ghi.

Các phép thử mới dùng 5.600 lượt mô phỏng và 32 lượt đối chiếu lại DEER, toàn bộ trên tập xác thực. Mã và kết quả chi tiết ở `runs/p3-val-deer-budget-priority-20261205/`. Dùng `compare.py` cho phép thử xếp hạng, `small_swaps.py` cho phép thử chuyển đoạn nhỏ, và `score_quality.py` cho phân tích trạng thái bị loại. Chạy từ thư mục gốc repo với `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`. Các tệp `comparisons.csv` ghi khoảng ghép cặp theo câu.
