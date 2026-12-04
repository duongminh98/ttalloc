# Review P3 trên checkpoint năm lượt giải

**Kết quả review cấu hình:** đạt. Kiểm tra cấu hình, xuất xứ bộ ước lượng, cách ghép cặp và điều kiện ngân sách trước khi công bố kết quả. Review thực hiện độc lập với quy trình chạy.

- 21 cấu hình nạp được và dùng mã ghi dữ liệu 4c7298df1c40. Phạm vi gồm 560 câu, seed 0–4, 200 lượt rút và sáu mức ngân sách theo kế hoạch.
- Bản 500 câu nạp được qua cây làm việc riêng, khớp snapshot huấn luyện gốc. Hai bản 500 và 1.000 câu dùng chung snapshot tập kiểm tra. Phép so sánh trực tiếp kiểm tra từng khóa tập, lô, ngân sách, lượt rút, câu và seed.
- Kiểm tra cấu trúc bằng số token cho thấy biến thể cần giữ trước nhiều token nhất vẫn dư 55.680 token tại mức ngân sách thấp nhất.
- 62 bài kiểm tra tổng hợp về cấu hình, mô phỏng và khóa cấu hình đạt. Một bài ngoài tập được chọn.
- Đã bổ sung so sánh ghép cặp giữa các quy trình và giới hạn chờ kết quả chỉnh tham số hoặc tệp mô hình. Kết quả cổng G2 chỉ áp dụng cho phạm vi năm lượt giải.

Dữ liệu đã đồng bộ gồm 3.301 chuỗi. Snapshot đánh giá ghép cặp chứa 2.800 chuỗi, tương ứng đủ 560 câu ở mỗi seed từ 0 đến 4. Seed thứ sáu còn thiếu 59 câu và được lưu trong checkpoint gốc.
