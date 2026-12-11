# Kế hoạch demo phân bổ token trực tiếp trên GPU

Trong buổi demo, mô hình sinh lời giải ngay trên GPU và trang web cập nhật theo từng vòng. Người trình bày có thể cho chạy tự động, tạm dừng ở điểm quyết định, chạy một vòng hoặc kết thúc lượt demo. Cuối phần trình bày, mở bảng kết quả GPU đã đo trên 500 câu để đặt ví dụ nhỏ vào bối cảnh.

## Kịch bản khoảng 5 phút

| Thời gian | Thao tác | Điều xuất hiện trên màn hình |
|---|---|---|
| 0:00–0:40 | Mở lô 4–8 câu công khai đã tập dượt, chọn **quỹ 40%** và một seed. Bấm **Chạy DEER**. | Quỹ tổng token, token đã dùng và trạng thái từng câu cập nhật khi GPU chạy. |
| 0:40–1:30 | Để DEER chạy vài vòng. Bấm **Tạm dừng ở điểm quyết định tiếp theo**, xem cách cấp token, rồi bấm **Tiếp tục**. | Danh sách câu dừng, câu xin thêm và số token thực tế được cấp. Khi xong, giữ kết quả DEER trên màn hình. |
| 1:30–3:30 | Bấm **Chạy bộ ước lượng** với cùng câu hỏi, seed và quỹ. Bật **Tạm dừng khi thiếu quỹ**. | Khi quỹ không đủ cho các yêu cầu giải tiếp, bảng hiện câu nào xin thêm, điểm ưu tiên, câu nào được cấp và lý do câu còn lại dừng. Người trình bày mở một câu, rồi bấm **Chạy một vòng** để GPU thực hiện quyết định đó. |
| 3:30–4:15 | Bấm **Tiếp tục** cho lô nhỏ chạy hết. | Hai cột hiện số câu đúng, token thực dùng và kết quả từng câu. Có thể mở một câu mà hai phương pháp có quyết định khác nhau. |
| 4:15–5:00 | Mở **Kết quả GPU trên 500 câu**. | Ba seed ở quỹ 40%. DEER đạt 77,67%, bộ ước lượng đạt 81,93%, chênh 4,27 điểm phần trăm. [Báo cáo GPU trên MATH-500](ket-qua-e5-quy-40.md) |

Thời lượng tùy tốc độ của lô demo. Tập dượt trên đúng máy trước buổi trình bày để chọn số câu vừa đủ. Làm nóng mô hình trước khi mở màn hình cho người xem.

## Màn hình trực tiếp

```text
GPU ĐANG CHẠY  ·  QUỸ 40%  ·  SEED 0  ·  VÒNG 3
[Chạy DEER] [Chạy bộ ước lượng]
[Tạm dừng] [Chạy một vòng] [Tiếp tục] [Kết thúc lượt]
[ ] Tạm dừng khi quỹ không đủ

Đã dùng █████░░      Phần còn có thể cấp: … token
Câu    Trạng thái hiện tại    Xin thêm    Được cấp    Lý do
A      Đã trả lời             —           —
B      Chờ quyết định         …           0           Thiếu quỹ
C      Chờ sinh tiếp          …           …           Ưu tiên cao hơn

[So sánh kết quả lô demo] [Kết quả GPU trên 500 câu]
```

Các trạng thái lấy từ bộ điều khiển đang chạy. Đồng hồ quỹ thể hiện cả token đã dùng và phần có thể cấp sau khi chừa dự trữ. Khi bấm **Tạm dừng**, lượt sinh hiện tại hoàn tất rồi máy chờ ở điểm quyết định an toàn. **Chạy một vòng** thực hiện đúng một vòng và quay lại trạng thái chờ. **Kết thúc lượt** giữ kết quả đã có và ghi số câu hoàn thành, cùng số câu còn dở.

## Cách dựng

1. Dùng lại runner GPU, bộ đếm token và bộ bảo vệ quỹ. Bổ sung sự kiện ngay sau khi quyết định cấp token và trước khi gọi sinh đoạn. Sau khi sinh, gửi sự kiện cập nhật chi phí, lời giải hoặc kết quả chấm nếu có. Nút điều khiển chỉ tác động ở ranh giới vòng.
2. Chạy DEER rồi chạy bộ ước lượng trên một GPU đã nạp mô hình. Giữ hai cột kết quả cạnh nhau. Khởi tạo quỹ độc lập, dùng cùng lô và seed, đặt lại prefix cache trước lượt thứ hai. Truyền sự kiện về trang web ngay khi máy tạo ra chúng.
3. Tập dượt một lô công khai có vòng thiếu quỹ, kiểm tra nút tạm dừng và chọn vị trí đáng dừng để giải thích. Ghi lại một lượt GPU tập dượt để dùng nếu kết nối gặp lỗi. Khi dùng bản ghi, gắn nhãn **Phát lại GPU**.

**Câu chốt.** “Ta vừa thấy hai phương pháp quyết định cấp thêm token ngay trong lúc mô hình giải bài. Trên 500 câu MATH-500 ở quỹ 40%, bộ ước lượng đạt 81,93%, so với 77,67% của DEER.”
