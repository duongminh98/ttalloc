# Tác động của việc thay bộ ước lượng trong bộ điều khiển gốc

## Phép so sánh

Qwen3-1.7B giải cùng 400 câu xác thực, với 200 lượt rút seed ghép cặp ở mỗi mức ngân sách. Ngân sách được tính theo tỷ lệ chi phí giải đầy đủ. Bộ điều khiển, giá tối thiểu, tập độ dài để tính lợi ích, quy tắc chia token, chi phí thăm dò và phần dự trữ cho đáp án giống nhau ở ba phiên bản. Các phiên bản chỉ khác ở xác suất đúng mà bộ ước lượng trả về tại từng mức token. Thử nghiệm chạy trên CPU với nhật ký đã lưu.

Bản gốc là bộ đã dùng trong lần đánh giá P2 ban đầu sau khi mở rộng lên 1.000 câu huấn luyện. Bản trung gian bổ sung dự đoán lợi ích trực tiếp. Bản mới nhất đọc thêm phần cuối lời giải trước điểm quyết định. Tương quan lợi ích đo riêng trên tập xác thực lần lượt là 0,2086, 0,3202 và 0,3333.

## Số câu đúng trung bình trên 400 câu

| Ngân sách | Gốc | Trung gian | Mới nhất | Mới nhất trừ gốc (điểm phần trăm, khoảng 98,75%) | Token thực dùng gốc / mới nhất |
|---|---:|---:|---:|---:|---:|
| 20% | 261,67 | 261,07 | 260,81 | −0,21 [−1,81; +1,41] | 387.658 / 387.667 |
| 30% | 306,48 | 305,69 | 303,99 | −0,62 [−1,84; +0,52] | 581.571 / 581.578 |
| 40% | 320,21 | 321,22 | 320,72 | +0,13 [−0,71; +0,97] | 775.487 / 775.487 |
| 50% | 328,55 | 329,20 | 329,80 | +0,31 [−0,45; +1,14] | 969.403 / 969.345 |

Các khoảng tin cậy dùng 5.000 lần lấy mẫu lại theo câu hỏi và hiệu chỉnh Bonferroni cho bốn mức ngân sách của so sánh chính. Các số trung bình được làm tròn độc lập. Cả bốn khoảng đều chứa 0.

## Quyết định nào thay đổi?

Mỗi lượt cấp thực tế được ghi sau bước bảo vệ ngân sách, gồm giới hạn dưới và trên của đoạn. Một câu được tính là đổi quyết định nếu một trong hai hạn mức hoặc số lượt cấp khác nhau khi dùng bộ mới. Hai cột cuối so sánh đáp án cuối cùng của cùng câu và seed giữa hai lần chạy.

| Ngân sách | Câu đổi cách cấp token | Câu đổi số lượt cấp | Gốc sai, mới đúng | Gốc đúng, mới sai |
|---|---:|---:|---:|---:|
| 20% | 116,48 | 115,85 | 17,06 | 17,91 |
| 30% | 151,93 | 150,69 | 9,29 | 11,78 |
| 40% | 180,83 | 179,98 | 7,25 | 6,73 |
| 50% | 205,80 | 205,28 | 7,14 | 5,89 |

Ở 30%, trong 11,78 câu từ đúng thành sai có 10,30 câu được cấp ít token suy luận hơn trước. Trong 9,29 câu từ sai thành đúng có 7,07 câu được cấp nhiều token suy luận hơn. Ở 50%, phân bổ thay đổi trên hơn nửa lô nhưng chỉ khoảng 13 câu đổi trạng thái đúng/sai.

Trên 20 lượt cách đều ở mỗi mức ngân sách, kiểm tra quyết định hiệu lực đầu tiên khác nhau. Ở mức 20%, trung bình 42,25 câu bị dừng bởi ngưỡng giá thích nghi khi dùng bộ mới trong khi bộ gốc cho tiếp tục. Có 57,30 câu theo chiều ngược lại. Ở 50%, các số tương ứng là 87,80 và 20,25; ngoài ra 76,00 câu bị dừng bởi giá sàn khi dùng bộ gốc trong khi bộ mới cho tiếp tục. Đây là mô tả của hai lần chạy có quỹ chung. Quyết định ở mỗi câu còn phụ thuộc vào ngân sách còn lại sau khi cấp cho các câu khác.

## Đối chiếu đường cong thực nghiệm và kiểm tra tính đúng

Dùng lại số đo cùng lượt rút của DEER và của bộ điều khiển được cung cấp đường cong thực nghiệm từ các seed khác. Ở mức 40%, cấu hình đường cong đạt 327,65 câu đúng, DEER đạt 324,34; chênh lệch khoảng 0,83 điểm phần trăm, dưới tiêu chí 2 điểm. Ở mức 50%, cấu hình đường cong dùng 782.513 token, thấp hơn mức 955.228 token của DEER; cùng trần không bảo đảm cùng chi tiêu. Việc thay bộ ước lượng học được không thay đổi hai cấu hình đối chiếu này.

Bản gốc tái lập chính xác 320.000 kết quả ghép cặp của lần chạy trước về tính đúng, token suy luận, tổng chi phí, điểm dừng và kiểu dừng. Một lượt ở mỗi mức cũng được chạy lại với bộ nhớ đệm dự đoán ban đầu rỗng, cho kết quả khớp ở cả ba phiên bản. Mọi lượt đều nằm trong ngân sách. Các số liệu là thăm dò trên tập xác thực; chưa mở tập kiểm tra độc lập.
