# Phân bổ token ở mức ngân sách thấp

Phép thử ghép cặp dùng 400 câu xác thực, tám lượt giải đã ghi cho mỗi câu và 200 lượt rút chung ở mỗi mức ngân sách. Các phương án dùng cùng câu, seed, quỹ và cách đếm token. Với các phương án phân bổ, yêu cầu đoạn đầu, ngưỡng dừng và trần mỗi câu lấy từ cấu hình chính P3. Thay đổi 512 hoặc 1.024 chỉ áp dụng cho các đoạn tiếp theo. Phép thử chạy trên CPU và dùng lại các mô hình đã lưu.

| Cách cấp đoạn tiếp theo | Độ chính xác ở quỹ 20% | Độ chính xác ở quỹ 30% |
|---|---:|---:|
| DEER | 67,59% | 77,44% |
| Cấu hình chính P3, 1.024 token | 65,42% | 76,64% |
| Giữ điểm đa mốc của P3, đổi đoạn thành 512 token | 65,43% | 76,03% |
| Dùng dự đoán tại mốc 512 của bộ ước lượng P3, đoạn 512 token | 66,85% | 74,36% |
| Dùng dự đoán tại mốc 1.024 của bộ ước lượng P3, đoạn 1.024 token | 65,26% | 76,77% |
| Dự đoán kết quả của hành động tiếp tục, đoạn 512 token | **67,63%** | 75,65% |
| Dự đoán kết quả của hành động tiếp tục, đoạn 1.024 token | 65,14% | **76,95%** |

Tại mỗi mức, lượng token thực dùng chênh nhau dưới 0,02% giữa các phương án. Quỹ 20% dùng trung bình khoảng 387.660 token cho 400 câu, quỹ 30% khoảng 581.590 token. Chi phí đã gồm token suy luận, gợi đáp án ở điểm kiểm tra và trả lời cuối.

Hai bộ dự đoán theo hành động đã được huấn luyện ở P2. Chúng dự đoán riêng xác suất sai thành đúng và đúng thành sai tại điểm kết thúc của một đoạn mô phỏng. Điểm ưu tiên là hiệu hai xác suất chia cho chi phí danh nghĩa của đoạn. Lượt thử chính dùng cùng độ dài danh nghĩa để tính điểm và lượng quỹ dự kiến. Đoạn thực tế có thể ngắn hơn do mốc chuyển ý, kết thúc tự nhiên hoặc giới hạn quỹ.

Ở mức 20%, bản dự đoán theo hành động với đoạn 512 token tăng 2,20 điểm phần trăm so với cấu hình chính P3. Trung bình trên 400 câu, số trường hợp đang trả lời sai và có thể trả lời đúng sau khi phát lại một đoạn tối đa 512 token giảm từ 33,06 xuống 26,64. Chỉ số phát lại đo cơ hội tại từng câu. Việc cấp thêm cho các câu đó cùng lúc còn phụ thuộc quỹ chung. Ở mức 30%, phương án này thấp hơn cấu hình chính 0,98 điểm và thấp hơn DEER 1,79 điểm. Đổi đoạn từ 1.024 xuống 512 mà giữ điểm đa mốc gần như không đổi độ chính xác ở mức 20%.

Các khoảng bootstrap ghép theo câu cho 28 phép so sánh đồng thời cho thấy bản theo hành động 512 cải thiện so với cấu hình chính ở quỹ 20% (+0,33 đến +4,28 điểm phần trăm). Khoảng so với DEER tại mức này chứa 0. Tập xác thực đã được dùng trong quá trình phát triển, nên kết quả phục vụ lựa chọn giả thuyết cho lần xác nhận độc lập.

## Tách điểm ưu tiên khỏi độ dài tính vào quỹ

Chạy thêm 800 lượt với đoạn tối đa 512 token. Hai biến thể chỉ thay điểm xếp hạng, còn bộ điều khiển tiếp tục dùng độ dài từ cách tính đa mốc cũ khi tính giá token.

| Điểm ưu tiên mới, giữ cách tính quỹ cũ | Độ chính xác ở quỹ 20% | Độ chính xác ở quỹ 30% |
|---|---:|---:|
| Dự đoán tại mốc 512 của bộ ước lượng P3 | 65,29% | 75,14% |
| Dự đoán kết quả của hành động tiếp tục | 65,96% | 76,35% |

Ở quỹ 20%, dùng dự đoán theo hành động để xếp hạng và dùng 512 token để tính quỹ cho kết quả cao hơn 1,67 điểm phần trăm so với chỉ đổi điểm xếp hạng. Ở quỹ 30%, thứ tự đảo chiều với chênh lệch 0,70 điểm. Hai khoảng đã hiệu chỉnh đều chứa 0. Kết quả gợi ý cách tính quỹ góp phần vào cải thiện ở 20% và tác động có thể phụ thuộc mức ngân sách.

Trong các cấu hình đã thử, bản theo hành động 512 có dấu hiệu cải thiện ở quỹ 20% và giảm ở quỹ 30%. Chưa xác nhận được một cấu hình cải thiện ổn định ở hai mức. Kết quả P3 và cổng G2 giữ theo lần đánh giá đã khóa.

Mã chạy và đầu ra nằm ở `runs/p3-val-allocation-followup-20261204/`. `means.csv` ghi độ chính xác và chi phí, `comparisons.csv` ghi các phép so ghép, `per_question.parquet` ghi kết quả từng câu, và thư mục `rank-only/` ghi lượt thử chỉ đổi điểm xếp hạng. Để tái lập trên cùng workspace, chạy `.venv/bin/python runs/p3-val-allocation-followup-20261204/run.py` với `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`, sau đó chạy lại lệnh với `--rank-only`.
