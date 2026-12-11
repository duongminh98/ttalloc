# Kế hoạch demo kết quả GPU ở quỹ 40%

**Thời lượng khoảng 5 phút.** Dùng sáu lượt đã chạy trên RTX 3090. Hai phương pháp giải cùng 500 câu MATH-500, với cùng trần 959.799 token cho mỗi lượt và ba seed ghép cặp. Giao diện đọc dữ liệu đã ghi từ GPU để có thể chuyển seed và mở từng câu ngay trong buổi trình bày.

## Demo diễn ra như thế nào

| Thời gian | Thao tác trên màn hình | Điều người xem thấy |
|---|---|---|
| 0:00–0:30 | Mở **Quỹ 40% → Seed 0**. Chỉ vào trần token chung và hai thanh token đã dùng. | DEER dùng 959.758 token, bộ ước lượng dùng 959.471 token. Cả hai nằm trong cùng giới hạn. |
| 0:30–1:30 | Hiện hai thẻ độ chính xác cạnh nhau. | DEER đúng 384/500 câu. Bộ ước lượng đúng 414/500 câu. Chênh lệch ròng là 30 câu ở seed 0. |
| 1:30–3:00 | Bấm **Chỉ bộ ước lượng đúng**, mở một câu trong danh sách. Sau đó bấm **Chỉ DEER đúng** và mở một câu ở chiều ngược lại. | Seed 0 có 38 câu chỉ bộ ước lượng đúng và 8 câu chỉ DEER đúng. Mỗi dòng cho thấy kết quả đúng sai, token suy luận, token thăm dò, token trả lời và số vòng ở mỗi phương pháp. |
| 3:00–4:15 | Chuyển lần lượt sang **Seed 1**, **Seed 2** và **Cả ba seed**. | Bộ ước lượng đúng hơn lần lượt 30, 8 và 26 câu. Trung bình là 81,93% với bộ ước lượng và 77,67% với DEER. |
| 4:15–5:00 | Chốt tại màn hình tổng hợp. | Trên 500 câu MATH-500 ở quỹ 40%, bộ ước lượng hơn DEER 4,27 điểm phần trăm khi chạy thật. Phạm vi kết quả là lô và mức quỹ đang hiển thị. |

[Báo cáo chạy thật ở quỹ 40%](ket-qua-e5-quy-40.md)

## Bố cục màn hình

```text
KẾT QUẢ GPU  ·  MATH-500  ·  QUỸ 40%
[Seed 0]  [Seed 1]  [Seed 2]  [Cả ba seed]

DEER                             BỘ ƯỚC LƯỢNG
384/500 câu đúng                 414/500 câu đúng
959.758 / 959.799 token          959.471 / 959.799 token

[Cả hai đúng 376]  [Chỉ DEER đúng 8]  [Chỉ bộ ước lượng đúng 38]  [Cả hai sai 78]

Bấm một câu → Đúng/sai | Suy luận | Thăm dò | Trả lời | Số vòng
```

Ở chế độ **Cả ba seed**, vẽ ba cặp điểm nối để cho thấy chênh lệch ở từng seed. Bảng dưới dùng số liệu chạy thật.

| Seed | DEER đúng | Bộ ước lượng đúng | Chỉ DEER đúng | Chỉ bộ ước lượng đúng |
|---:|---:|---:|---:|---:|
| 0 | 384/500 | 414/500 | 8 | 38 |
| 1 | 399/500 | 407/500 | 25 | 33 |
| 2 | 382/500 | 408/500 | 19 | 45 |

## Chuẩn bị bản demo

1. Xuất dữ liệu hiển thị từ `per_question.parquet` của sáu lượt GPU và ghép theo câu hỏi, seed. Dùng ID trung tính cho các câu. Nhóm các cột token thành suy luận, thăm dò và trả lời để tổng trên giao diện khớp số chạy thật.
2. Dựng một trang web từ tệp dữ liệu đã xuất với bộ chọn seed, bộ lọc kết quả ghép cặp và bảng chi tiết từng câu. Gắn nhãn **Kết quả GPU đã ghi** cạnh tiêu đề. Dùng số đếm và nhãn trong biểu đồ để người xem theo dõi trên màn hình chiếu.
3. Chọn trước hai câu ở hai chiều khác nhau để có thể mở trong vài giây. Tập dượt trên máy trình chiếu và lưu ảnh tĩnh của màn hình seed 0, một câu đối chiếu và bảng cả ba seed.

**Câu chốt.** “Ở quỹ 40%, trên cùng 500 câu, bộ ước lượng đạt 81,93%, so với 77,67% của DEER. Cả sáu lượt chạy đều tuân thủ cùng trần token.”
