# Kế hoạch demo phát lại log GPU

**Thời lượng khoảng 5 phút.** Ghi trước hai lượt chạy thật trên GPU, một lượt DEER và một lượt dùng bộ ước lượng, với cùng lô nhỏ, seed và quỹ 40%. Khi trình bày, giao diện phát log theo vòng. Người trình bày điều khiển tốc độ, tạm dừng, tua bước và mở chi tiết từng câu ngay tại điểm cần giải thích.

## Demo diễn ra như thế nào

| Thời gian | Thao tác | Điều người xem thấy |
|---|---|---|
| 0:00–0:40 | Mở lô 4–8 câu công khai. Chỉ ra quỹ chung, seed và nhãn **Phát lại từ lần chạy GPU**. | Hai phương pháp bắt đầu từ cùng câu hỏi và cùng trần token. |
| 0:40–1:30 | Bấm **Phát**. Để tiến qua vài vòng rồi bấm **Tạm dừng**. | Hai cột DEER và bộ ước lượng cập nhật câu đã trả lời, câu muốn giải tiếp, token đã dùng và phần quỹ còn cấp được. |
| 1:30–3:15 | Bấm **Đến vòng thiếu quỹ**. Mở hai câu đang cùng xin thêm token. Bấm **Vòng tiếp** rồi **Vòng trước** nếu muốn chỉ lại quyết định. | Giao diện cho thấy câu nào được cấp, cấp bao nhiêu và ở cột dùng bộ ước lượng thì câu nào được xếp ưu tiên cao hơn. |
| 3:15–4:00 | Bấm **Đến kết quả**. Mở một câu mà hai bên cho kết quả chấm khác nhau. | Lô demo hiện số câu đúng, token thực dùng và các quyết định đã ghi cho câu đó. |
| 4:00–5:00 | Mở **Kết quả GPU trên 500 câu**. Chuyển qua ba seed rồi chốt số trung bình. | Ở quỹ 40%, bộ ước lượng đạt 81,93%, DEER đạt 77,67%, chênh 4,27 điểm phần trăm. [Báo cáo GPU trên MATH-500](ket-qua-e5-quy-40.md) |

## Bố cục màn hình

```text
PHÁT LẠI TỪ LẦN CHẠY GPU  ·  QUỸ 40%  ·  SEED 0
[Phát/Tạm dừng] [Vòng trước] [Vòng tiếp] [Tốc độ]
[Đến vòng thiếu quỹ] [Đến kết quả]

DEER                            BỘ ƯỚC LƯỢNG
Vòng …  |  Đã dùng … token      Vòng …  |  Đã dùng … token
A  Đã trả lời                   A  Đã trả lời
B  Được cấp thêm                B  Dừng vì thiếu quỹ
C  Dừng vì thiếu quỹ            C  Được cấp thêm

[Bấm để xem chi tiết một câu]    [Kết quả GPU trên 500 câu]
```

Bố cục trên minh họa giao diện. Khi phát, mỗi cột tiến theo đúng thứ tự vòng trong log của phương pháp đó. Nếu một bên hoàn thành sớm hơn, cột đó giữ kết quả cuối. Quỹ đã dùng và phần còn cấp được hiển thị riêng để người xem thấy phần dự trữ cho thăm dò và trả lời.

## Dữ liệu cần chuẩn bị

1. Bổ sung ghi sự kiện ở hai điểm trong runner. Sau khi cấp quỹ, lưu câu hỏi, số token xin thêm, số được cấp, lý do và điểm xếp hạng nếu có. Sau khi sinh đoạn, lưu token thực dùng, trạng thái mới và kết quả chấm khi câu kết thúc.
2. Chạy lô demo một lần cho mỗi phương pháp trên cùng GPU. Chọn trước một vòng thiếu quỹ có quyết định khác nhau và lưu vị trí đó trong log để nút **Đến vòng thiếu quỹ** mở đúng ví dụ. Các tệp tổng hợp hiện có cung cấp số liệu cho bảng 500 câu. Phần phát từng quyết định cần log chi tiết của lô demo.
3. Dựng ứng dụng web đọc hai tệp log đã xuất và bảng kết quả GPU. Gói dữ liệu cùng trang để có thể mở trên máy trình chiếu. Kiểm tra các nút phát và tua vòng, tổng token và kết quả cuối khớp với log, rồi tập dượt toàn bộ kịch bản.

**Câu chốt.** “Ta vừa xem lại cách hai phương pháp chia cùng một quỹ token trong các lượt chạy GPU. Trên 500 câu MATH-500 ở quỹ 40%, bộ ước lượng đạt 81,93%, so với 77,67% của DEER.”
