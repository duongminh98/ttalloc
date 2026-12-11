# Kế hoạch demo phát lại log GPU

**Thời lượng khoảng 5 phút.** Ghi trước hai lượt chạy thật trên GPU, một lượt DEER và một lượt Phương pháp thích ứng, với cùng lô nhỏ, seed và quỹ 40%. Khi trình bày, giao diện phát log theo vòng. Người trình bày điều khiển tốc độ, tạm dừng, tua bước và mở chi tiết từng câu ngay tại điểm cần giải thích.

## Demo diễn ra như thế nào

| Thời gian | Thao tác | Điều người xem thấy |
|---|---|---|
| 0:00–0:40 | Mở lô 4–8 câu công khai. Chỉ ra quỹ chung, seed và nhãn **Phát lại từ lần chạy GPU**. | Hai phương pháp bắt đầu từ cùng câu hỏi và cùng trần token. |
| 0:40–1:30 | Bấm **Phát**. Để tiến qua vài vòng rồi bấm **Tạm dừng**. | Hai cột DEER và Phương pháp thích ứng cập nhật câu đã trả lời, câu muốn giải tiếp, token đã dùng và phần quỹ còn cấp được. |
| 1:30–3:15 | Bấm **Đến vòng thiếu quỹ**. Mở hai câu đang cùng xin thêm token. Bấm **Vòng tiếp** rồi **Vòng trước** nếu muốn chỉ lại quyết định. | Giao diện cho thấy câu nào được cấp, cấp bao nhiêu và ở cột Phương pháp thích ứng thì câu nào được xếp ưu tiên cao hơn. |
| 3:15–4:00 | Bấm **Đến kết quả**. Mở một câu mà hai bên cho kết quả chấm khác nhau. | Lô demo hiện số câu đúng, token thực dùng và các quyết định đã ghi cho câu đó. |
| 4:00–5:00 | Mở **Kết quả GPU trên 500 câu**. Chuyển qua ba seed rồi chốt số trung bình. | Ở quỹ 40%, Phương pháp thích ứng đạt 81,93%, DEER đạt 77,67%, chênh 4,27 điểm phần trăm. [Báo cáo GPU trên MATH-500](ket-qua-e5-quy-40.md) |

## Ví dụ mở đầu đã ghi

Demo dùng tám câu xác thực, cùng seed và quỹ 25.569 token cho mỗi phương pháp. Khi mở gói đã đóng, **Câu 5** được chọn sẵn. Dùng **Đến lần cắt đoạn**, **Đến lần cấp tiếp** và **Đến lúc dừng giải** để đối chiếu hai cột. DEER dừng Câu 5 ở vòng 9 và trả lời sai. Phương pháp thích ứng cấp thêm 1.024 token ở vòng 12 rồi trả lời đúng ở vòng 13. Mở **Vì sao hai bên quyết định khác nhau?** để đối chiếu việc DEER dừng theo quy tắc và cách Phương pháp thích ứng xếp Câu 5 thứ hai khi ba câu cùng xin thêm token. Ba nút trong phần giải thích tua trực tiếp tới vòng 9, 12 và 13.

DEER đúng 4/8 câu và dùng 25.279 token. Phương pháp thích ứng đúng 6/8 câu và dùng 25.529 token. Mở **So sánh lô demo** để đối chiếu hai câu đổi từ sai sang đúng. Câu 5 dùng 4.340 so với 3.136 token suy luận. Câu 4 dùng 2.946 so với 4.916 token suy luận. Bấm vào một kết quả để xem lại vòng câu dừng và được chấm. Lô tám câu phục vụ trình diễn. Số liệu trên 500 câu được đặt ở tab riêng.

## Bố cục màn hình

```text
PHÁT LẠI TỪ LẦN CHẠY GPU  ·  QUỸ 40%  ·  SEED 0
[Phát/Tạm dừng] [Vòng trước] [Vòng tiếp] [Tốc độ]
[Đến vòng thiếu quỹ] [Đến kết quả]

DEER                            PHƯƠNG PHÁP THÍCH ỨNG
Vòng …  |  Đã dùng … token      Vòng …  |  Đã dùng … token
A  Đã trả lời                   A  Đã trả lời
B  Được cấp thêm                B  Dừng vì thiếu quỹ
C  Dừng vì thiếu quỹ            C  Được cấp thêm

[Bấm để xem chi tiết một câu]    [Kết quả GPU trên 500 câu]
```

Bố cục trên minh họa giao diện. Khi phát, mỗi cột tiến theo đúng thứ tự vòng trong log của phương pháp đó. Nếu một bên hoàn thành sớm hơn, cột đó giữ kết quả cuối. Quỹ đã dùng và phần còn cấp được hiển thị riêng để người xem thấy phần dự trữ cho thăm dò và trả lời.

## Trang demo và dữ liệu

1. Ghi log với `ttalloc online run --trace`. Sau khi cấp quỹ, runner lưu số token xin thêm, số được cấp, lý do và điểm ưu tiên nếu có. Sau khi sinh đoạn, log lưu văn bản, số token thực sinh, mốc chuyển ý hoặc điểm kết thúc, số token suy luận, thăm dò và trả lời.
2. Chạy lô demo một lần cho mỗi phương pháp trên cùng GPU. Chọn trước một vòng thiếu quỹ có quyết định khác nhau và lưu vị trí đó trong log để nút **Đến vòng thiếu quỹ** mở đúng ví dụ. Các tệp tổng hợp hiện có cung cấp số liệu cho bảng 500 câu. Phần phát từng quyết định cần log chi tiết của lô demo.
3. Mở [trang demo](../demo/index.html) và nạp tệp chi tiết bằng **Mở log GPU**. Trang đi kèm đã có thời gian theo vòng và bảng kết quả 500 câu. Khi nạp log chi tiết, chọn một câu để xem văn bản tăng dần ở cả hai cột và tua cùng số liệu từng vòng. [Hướng dẫn ghi và xuất log](../demo/README.md)

**Câu chốt.** “Ta vừa xem lại cách hai phương pháp chia cùng một quỹ token trong các lượt chạy GPU. Trên 500 câu MATH-500 ở quỹ 40%, Phương pháp thích ứng đạt 81,93%, so với 77,67% của DEER.”
