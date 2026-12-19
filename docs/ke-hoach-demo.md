# Kế hoạch demo phát lại log GPU

**Thời lượng khoảng 5 phút.** Mở `demo/index.html` từ nhánh `main`. Demo nạp sẵn hai log GPU trên cùng tám câu xác thực, seed 0 và quỹ 40%. Chọn **Phát lại theo vòng** và giữ **Câu 5** để bắt đầu.

## Thứ tự quay

| Thời gian | Thao tác | Điều người xem thấy |
|---|---|---|
| 0:00–0:55 | Bấm **Câu 5**, rồi bấm **Vòng tiếp** một lần. Chỉ hai thẻ quyết định dưới đề bài. | Cả hai được cấp tối đa 1.536 token cho đoạn đầu. DEER sinh 551 token và Phương pháp thích ứng sinh 599 token trước mốc chuyển ý. |
| 0:55–3:20 | Tua đến vòng 8, rồi bấm **Vòng tiếp** qua từng vòng đến 13. | Vòng 9, DEER dừng theo quy tắc và trả lời sai. Vòng 12, Phương pháp thích ứng xếp Câu 5 thứ hai trong ba câu cùng xin token và cấp đủ 1.024 token. Vòng 13, Câu 5 được chấm đúng. |
| 3:20–3:40 | Mở **So sánh lô demo**, chỉ dòng **Câu 5**. | Phương pháp thích ứng giải đúng với 4.340 token suy luận. DEER giải sai với 3.136 token. |
| 3:40–4:10 | Ở dòng **Câu 4**, bấm **Đúng · Vòng 7** ở cột Phương pháp thích ứng, rồi bấm **Sai · Vòng 12** ở cột DEER. | Phương pháp thích ứng giải đúng với 2.946 token suy luận. DEER dừng vì thiếu quỹ và giải sai với 4.916 token. |
| 4:10–4:35 | Ở dòng **Câu 3**, bấm **Sai · Vòng 14** ở cột Phương pháp thích ứng. | Cả hai giải sai. Phương pháp thích ứng dùng thêm 1.996 token suy luận. Lô demo có 4/8 câu đúng với DEER và 6/8 với Phương pháp thích ứng. |
| 4:35–4:55 | Bấm tab **Kết quả 500 câu** và chỉ hai ô độ chính xác trung bình. | Ở quỹ 40%, Phương pháp thích ứng đạt 81,93% và DEER đạt 77,67%, chênh 4,27 điểm phần trăm. |

[Lời thoại từng vòng và bảng tra tám câu](kich-ban-quay-demo-cau-5.md) · [Báo cáo GPU trên MATH-500](ket-qua-e5-quy-40.md)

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
3. Mở trang demo để xem log đi kèm. Bấm tên một câu để đối chiếu hai quyết định và văn bản đã sinh theo từng vòng. Nút **Mở log GPU** dùng khi cần xem một tệp ghi khác. [Trang demo](../demo/index.html) · [Hướng dẫn ghi và xuất log](../demo/README.md)

**Câu chốt.** “Ta vừa xem lại cách hai phương pháp chia cùng một quỹ token trong các lượt chạy GPU. Trên 500 câu MATH-500 ở quỹ 40%, Phương pháp thích ứng đạt 81,93%, so với 77,67% của DEER.”
