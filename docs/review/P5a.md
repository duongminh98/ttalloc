# Review P5a

- Phạm vi P5.T1 nhóm 1, cấu hình E2/E6 và xuất phân rã E3 trên CPU. Mốc trước thay đổi `0317fcc`.
- Review độc lập kiểm tra ngân sách, điểm dừng, cách lấy giá cố định, bảo toàn cấu hình P3 và phạm vi lưới E6. Sau khi sửa, 70 kiểm thử tập trung đạt. Phép kiểm không nhìn trước bao gồm cả hai đường dự đoán của M1.
- Lần vết với ngân sách 1.301 token. B0 dùng 1.154 token suy luận và 25 token trả lời. B1 dùng thêm đúng 14 token gợi đáp án. O1 trả lời ở điểm `start` khi quỹ đúng bằng chi phí trả lời 28 token.
- Đã sửa nhãn loại điểm dừng O1, cách phân giải giá sàn từ cấu hình và điều kiện dừng hiệu chỉnh sau khi đạt mục tiêu chi tiêu. Bảng E3 xuất cả các chênh lệch liền kề. Đã đối chiếu O1 với vét cạn và với các chính sách trên dữ liệu tổng hợp.
- Kết luận review cấu hình và mã CPU đạt. Kết quả tập kiểm tra được báo riêng sau khi chạy cấu hình đã khóa.
