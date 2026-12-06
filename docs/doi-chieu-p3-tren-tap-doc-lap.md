# Đối chiếu bản phân bổ token trên tập toán độc lập

## Thiết kế trước khi chấm

Dùng tập `test_clean` đã khóa trong kế hoạch, gồm 30 câu AIME 2026 và 33 câu HMMT tháng 2/2026. Các câu xuất hiện sau khi Qwen3 được phát hành. Đã kiểm tra mã băm danh sách và xác nhận không có ID chung với các tập huấn luyện, xác thực và kiểm tra P3. Nhật ký các lần đánh giá trước không có lần dùng `test_clean` để chọn mô hình hoặc tham số. [Danh sách câu](../splits/test_clean.json) · [Nhật ký đánh giá](test-log.md)

- So DEER với bản DEER dùng bộ ước lượng sáu lượt để xếp hạng yêu cầu giải tiếp khi thiếu quỹ. Tái sử dụng đúng mô hình, hệ số hiệu chỉnh và tham số đã dùng trong lần đánh giá bổ sung của P3.
- Ghi 8 lượt giải mỗi câu với Qwen3-1.7B theo cấu hình ghi dữ liệu của P3. Kiểm tra đủ 504 khóa câu và seed cùng các bất biến của log trước khi chấm. Mô phỏng 200 lần rút ghép cặp mỗi mức quỹ, dùng chung lượt giải và hạn mức mỗi câu cho hai phương pháp. Hạn mức hiệu chỉnh từ lượng token của DEER.
- Mức chính là quỹ 40%, nơi bản mới cải thiện ở phép thử P3. Đo chênh lệch độ chính xác bằng điểm phần trăm, với khoảng tin cậy 95% từ 30.000 mẫu bootstrap ghép cặp theo câu hỏi. Xác nhận lợi thế trên tập này nếu cận dưới lớn hơn 0 và cả hai phương pháp đều trong quỹ. Báo cáo thêm tổng token thực dùng để đối chiếu mức chi tiêu. Các mức 20%, 30%, 50%, 70% và 100% dùng để mô tả và ghi riêng.

Tập độc lập có 63 câu. Tám lượt giải cho mỗi câu giúp đo biến động do quá trình sinh, còn đơn vị suy luận thống kê vẫn là câu hỏi. Nếu khoảng chênh lệch chứa 0, kết quả được ghi là chưa đủ bằng chứng xác nhận lợi thế.

Ước tính trước khi chấm từ độ phân tán chênh lệch theo câu ở quỹ 40% trên P3. Với giả định mức tăng và độ phân tán giữ nguyên, khoảng 95% ở 63 câu có nửa độ rộng xấp xỉ 0,68 điểm phần trăm. Xác suất phát hiện mức tăng 0,31 điểm phần trăm bằng phép kiểm hai phía xấp xỉ 15% theo xấp xỉ chuẩn. Đây là dự báo từ P3, còn tập độc lập có thể có mức tăng và độ phân tán khác.

[Cấu hình đề xuất](../configs/experiments/p3_branch_priority_independent.yaml) · [Kết quả P3 làm mốc](ket-qua-p3-bo-uoc-luong-sau-luot.md)
