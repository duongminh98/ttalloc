# Đánh giá bộ ước lượng lợi ích của việc giải tiếp

## Kết quả trên tập xác thực

Mô hình giải toán là Qwen3-1.7B. Dữ liệu huấn luyện gồm 1.000 câu, mỗi câu có bốn lượt sinh. Tập xác thực có 400 câu, mỗi câu có tám lượt sinh. Có 396 câu đóng góp điểm quyết định vào phép đo đa mức. Tập kiểm tra độc lập chưa được sử dụng trong nghiên cứu này.

| Chỉ số của bộ ước lượng | Bản trước | Ứng viên đa mức | Ngưỡng kế hoạch |
|---|---:|---:|---:|
| AUROC khi dừng ngay | 0,8753 | 0,8753 | ≥ 0,75 |
| Sai số hiệu chuẩn lớn nhất trong tám mức token | 0,0528 | 0,0340 | ≤ 0,05 |
| Tương quan Spearman của lợi ích, gộp các mức | 0,2086 | 0,3202 | ≥ 0,30 |
| Log loss trung bình | 0,4605 | 0,4601 | — |

Ứng viên giữ dự đoán khi dừng ngay. Một mô hình LightGBM bổ sung học mức thay đổi độ đúng khi giải tiếp từ đặc trưng tại điểm quyết định, mức token và các đặc trưng đơn giản của đề bài. Nhãn huấn luyện lấy trung bình giữa thay đổi đúng/sai trong chính lượt giải và thay đổi độ đúng trung bình ở các seed khác của cùng câu. Đề bài cùng các đặc trưng hiện có là đủ để dự đoán cho câu mới. Mô hình không cần quan sát các seed khác lúc sử dụng.

Hệ số phối hợp 0,75 được chọn trên các dự đoán ngoài fold theo câu hỏi của tập huấn luyện. Mỗi mức token có một hệ số dịch trên thang logit, học từ tập huấn luyện với trọng số cân bằng theo chuỗi. Chuỗi dài vì thế không chi phối việc hiệu chuẩn chỉ vì có nhiều điểm đo. Phiên bản thử trước khi cân bằng chuỗi đạt Spearman 0,3175 và sai số hiệu chuẩn lớn nhất 0,0546.

Hàm đánh giá của dự án đã tính lại các chỉ số từ tệp dự đoán. Với 1.000 lần bootstrap theo câu hỏi, khoảng 95% cho Spearman gộp là 0,271–0,369 và cho chênh lệch so với bản trước là +0,093 đến +0,131. Ngưỡng 0,30 của kế hoạch áp dụng cho ước lượng điểm gộp. Tương quan riêng ở từng mức nằm trong khoảng 0,213–0,288. Tập xác thực đã được dùng trong nhiều phép thăm dò.

## Tác dụng của phần lời giải đã sinh trong hàng chờ

Đây là một ứng viên riêng, dự đoán xác suất đáp án đang sai sẽ chuyển thành đúng theo nghĩa xác suất của biến cố sai → đúng trên toàn hàng chờ. Dữ liệu đầu vào bổ sung gồm từ ngữ, dấu hiệu toán học, mức lặp và log xác suất của token trong 64 và 256 token cuối trước điểm dừng. Cả hai bộ dùng cùng cách huấn luyện, nhãn và lượt cấp thêm tối đa 512 token.

| Điều kiện, trung bình trên 400 câu | Bộ hàng chờ trước | Bộ dùng phần lời giải đã sinh |
|---|---:|---:|
| Giới hạn khoảng nửa hàng chờ, số câu đúng | 255,99 | 259,71 |
| Trong đó các lượt sai → đúng | 23,61 | 27,66 |
| Trong đó các lượt đúng → sai | 1,62 | 1,95 |
| Token thực dùng | 344.056 | 343.765 |
| Cấp tiếp tới khi hết quỹ hoặc hết hàng chờ, số câu đúng | 271,57 | 271,30 |

Ở điều kiện khan hiếm suất, chênh lệch độ chính xác là +0,93 điểm phần trăm, khoảng 95% theo câu hỏi +0,06 đến +1,76. Khi cấp cho gần hết hàng chờ, chênh lệch là −0,07 điểm, khoảng 95% −0,20 đến +0,04. Thứ tự ưu tiên có ít cơ hội tác động trong điều kiện thứ hai. Khi tách nhóm đặc trưng, chỉ thêm thông tin văn bản và mức lặp cho 259,78 câu đúng, chỉ thêm thông tin log xác suất cho 259,47. Hai phép tách này mang tính mô tả.

Trên tập huấn luyện, mọi seed của một câu được giữ chung trong fold ngoài, cả huấn luyện lẫn hiệu chuẩn đều loại câu đang chấm. Chênh lệch lợi ích ròng giữa nhóm ưu tiên cao nhất và thấp nhất đạt +12,86 câu đúng trên 100 lượt, khoảng 95% +7,50 đến +18,45. Bản trước có chênh lệch +1,78, khoảng 95% −3,66 đến +7,11.

## Phạm vi sử dụng

Bộ đa mức đáp ứng ba tiêu chí về chất lượng ước lượng trên tập xác thực. Cổng toàn pha có thêm tiêu chí về bộ điều khiển dùng đường cong thực nghiệm khi so với DEER. Báo cáo cổng hiện hành ghi nhận tiêu chí đó chưa đạt. Chưa khóa cấu hình và chưa kết luận cải thiện độ chính xác đầu cuối trên dữ liệu độc lập.

Thư mục kết quả trong workspace là `runs/p2-prefix-estimator-20261127/`. Bản bàn giao có trọng số, mã suy luận, bộ kết nối với runner và báo cáo đo lường. Đã kiểm tra nạp lại bộ đa mức ở 256 trạng thái cho cả tám mức, bộ hàng chờ ở 32 trạng thái và đường đi thực của bộ điều khiển trên một lượt 400 câu.
