# Kế hoạch demo phân bổ token

**Thời lượng 5 phút.** Trình bày cho giảng viên và hội đồng. Màn hình chính cho thấy hai cách dùng cùng một quỹ token cho cùng một lô câu hỏi. Phần kết dùng số liệu GPU trên 500 câu để kiểm tra liệu khác biệt có xuất hiện ở quy mô lớn hơn.

## Kịch bản trình bày

| Thời gian | Màn hình | Thao tác và lời dẫn |
|---|---|---|
| 0:00–0:40 | Lô câu hỏi và quỹ chung | “Giả sử có nhiều câu phải giải cùng lúc. Khi quỹ chỉ đủ cho một câu nghĩ thêm, ta chọn câu nào?” |
| 0:40–1:20 | Hai cột DEER và bộ ước lượng | Bấm **Vòng tiếp** để xem các câu đủ điều kiện dừng và những câu muốn giải thêm. Cả hai phương pháp dùng cùng quy tắc dừng của DEER. |
| 1:20–2:40 | Vòng thiếu token | Tạm dừng tại vòng hai câu cùng xin thêm. Mở bảng **Vì sao chọn câu này?** để xem thứ tự ưu tiên, phần quỹ còn cấp được và quyết định thực tế ở mỗi cột. |
| 2:40–3:20 | Kết quả lô demo | Bấm **Đến kết quả**. Chỉ ra ở mỗi cột câu nào đổi đáp án, tổng token đã dùng và số câu đúng. |
| 3:20–5:00 | Kết quả chạy thật và độ khớp mô phỏng | Cho xem số liệu ba seed ở quỹ 40%, rồi giải thích ý nghĩa của G3 bằng hai cặp điểm mô phỏng và chạy thật. |

## Bố cục màn hình

```text
Lô 4 câu   |   Quỹ chung của mỗi phương pháp   |   Vòng 3 / 5
[Chạy lại]     [Vòng trước]     [Vòng tiếp]     [Đến kết quả]

DEER                              Bộ ước lượng sáu lượt
Đã dùng █████░░  Quỹ còn lại      Đã dùng █████░░  Quỹ còn lại
A   Dừng và trả lời               A   Dừng và trả lời
B   Được cấp tiếp                 B   Dừng vì thiếu quỹ
C   Dừng vì thiếu quỹ             C   Được cấp tiếp
D   Đã trả lời                    D   Đã trả lời

[Vì sao chọn ở vòng này?]         [Xem bảng 500 câu chạy thật]
```

Sơ đồ trên minh họa bố cục. Trong ví dụ diễn giải, A đã đủ điều kiện dừng, D đã xong, còn B và C cùng xin thêm một đoạn. Phần quỹ sau khi dành chỗ cho trả lời và thăm dò chỉ đủ cho một yêu cầu. Nếu bộ ước lượng xếp C cao hơn B, người xem bấm vào C để thấy trạng thái hiện tại, đoạn được cấp và đáp án cuối. Diễn giải điểm xếp hạng là **lợi ích ước lượng trên mỗi token được yêu cầu**. Dùng một lượt phát lại đã kiểm tra để lấy quyết định thực tế của DEER và của bộ ước lượng. Hiển thị quỹ, seed và nguồn phát lại ngay trên màn hình.

### Màn hình kết quả

- Biểu đồ chấm theo ba seed ở **quỹ 40%**. Nối hai kết quả cùng seed và ghi số trung bình **77,67% với DEER**, **81,93% với bộ ước lượng**, chênh **+4,27 điểm phần trăm**. Ghi rõ 500 câu MATH-500 và cùng quỹ tối đa 959.799 token mỗi lượt.
- Biểu đồ thứ hai dùng một đoạn ngang cho dải mô phỏng và một chấm cho trung bình chạy thật của mỗi phương pháp. Ở 40%, cả sáu lượt trong quỹ. Hai chấm vượt dải mô phỏng và bộ ước lượng cao hơn trung bình mô phỏng **4,16 điểm phần trăm**, vượt ngưỡng 3 điểm. Gắn **G3 không đạt** với biểu đồ này. [Số liệu chạy thật và G3](ket-qua-e5-quy-40.md)
- Khi quỹ 50% đã được xác minh, thêm một hàng riêng với cùng cách tính để trả lời câu hỏi liệu lợi thế có giữ được khi đổi quỹ.

## Chuẩn bị bản demo

1. Chọn một lô nhỏ có vòng thiếu quỹ mà thứ tự cấp token khác nhau. Chạy cả hai phương pháp trên cùng lô và seed. Xuất tệp phát lại gồm số vòng, ID hiển thị, đề xuất dừng hoặc tiếp tục, lượng được cấp, token đã dùng, quỹ còn cấp được và kết quả chấm. Lấy số nhạy cảm như điểm xếp hạng ở những vòng thực sự gọi bộ ước lượng. Dùng câu công khai hoặc dữ liệu minh họa riêng cho phần trình chiếu.
2. Dựng một trang web chạy từ tệp phát lại, có hai cột đồng bộ theo vòng. Dùng chữ và biểu tượng để phân biệt **Dừng**, **Cấp tiếp** và **Thiếu quỹ**. Bấm một câu để mở chi tiết, dùng nút tua bước để trở lại vòng vừa giải thích.
3. Đưa kết quả 500 câu vào tab riêng từ báo cáo đã xác minh. Kiểm tra số token trên giao diện khớp với tệp phát lại và cả hai cột dùng cùng trần. Tập dượt một lần trên máy trình chiếu và chuẩn bị sẵn ba ảnh màn hình của vòng thiếu quỹ, kết quả lô demo và bảng thực nghiệm để dùng khi cần.

**Câu kết trình bày.** “Khi quỹ chung bị chật, bộ ước lượng giúp chọn câu nào đáng nghĩ tiếp. Ở quỹ 40%, lựa chọn đó cải thiện kết quả khi chạy thật trên MATH-500. Mô phỏng vẫn cần hiệu chỉnh thêm để dự báo sát mức chính xác khi triển khai.”
