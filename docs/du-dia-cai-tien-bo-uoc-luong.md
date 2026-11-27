# Dư địa cải tiến bộ ước lượng đa mức

## Thiết kế thí nghiệm

Tập huấn luyện có 1.000 câu và bốn seed mỗi câu. Các phép đo đa mức trên tập xác thực dùng 24.821 điểm quyết định của 396 câu có điểm hợp lệ. So sánh hàng chờ ghép cặp đầy đủ 400 câu qua 200 lần rút. Mọi bộ ước lượng chỉ học trên tập huấn luyện. Tập xác thực đã được dùng trong nhiều phân tích thăm dò. Tập kiểm tra độc lập chưa được dùng.

Bộ đa mức gồm phần dự đoán xác suất đúng và phần dự đoán thay đổi khi giải tiếp. Thử nghiệm chính giữ cố định hệ số phối hợp 0,75, hệ số hiệu chuẩn theo mức token, nhãn và thuật toán đã dùng cho từng phần. Thay đổi duy nhất ở đầu vào là thêm đặc trưng văn bản, mức lặp và log xác suất từ 64 và 256 token gần nhất tính tới thời điểm quyết định. Hai phiên bản chỉ thêm thông tin vào một phần giúp xác định nơi đóng góp nhiều nhất.

| Phần được đọc thêm tiền tố | AUROC dừng ngay | Spearman lợi ích gộp | ECE lớn nhất | Log loss trung bình |
|---|---:|---:|---:|---:|
| Bộ đã bàn giao | 0,8753 | 0,3202 | 0,0340 | 0,4601 |
| Phần dự đoán xác suất đúng | 0,8784 | 0,3305 | 0,0364 | 0,4567 |
| Phần dự đoán thay đổi | 0,8753 | 0,3229 | 0,0337 | 0,4599 |
| Cả hai phần | 0,8784 | 0,3333 | 0,0360 | 0,4571 |

Với 1.000 lần lấy mẫu lại theo câu hỏi, chênh lệch Spearman gộp giữa phiên bản cả hai phần và bản đã bàn giao là +0,0132, khoảng 95% từ +0,0063 tới +0,0204. Spearman gộp dùng lợi ích thực nghiệm của các seed khác trên cùng câu. Đối với thay đổi đúng/sai ngay trên lượt đang chạy, tương quan chỉ tăng từ 0,2426 lên 0,2443, khoảng 95% cho chênh lệch từ −0,0019 tới +0,0053. Với sai số log loss, khoảng chênh lệch là −0,0078 tới +0,0017. Các khoảng đều áp dụng cho cặp mô hình cố định trên tập xác thực.

Một thử nghiệm khác chọn trọng số phối hợp riêng cho từng mức trên dự đoán ngoài fold của tập huấn luyện. Với các đầu vào cũ, Spearman tăng lên 0,3250, ECE lớn nhất là 0,0346 và log loss tăng lên 0,4613. Đổi trọng số đơn thuần đem lại mức đánh đổi kém hấp dẫn hơn phương án bổ sung thông tin tiền tố trong phép đo này.

## Mức 256 token đang học từ nhãn nào?

Theo định nghĩa đa mức hiện hành, câu trả lời ở chân trời h được lấy tại điểm cuối của dãy chuẩn còn nằm trong giới hạn, hoặc khi chuỗi kết thúc tự nhiên. Khi chưa tới điểm chuẩn tiếp theo, câu trả lời được lấy lại ở vị trí xuất phát. Trên 24.821 điểm xác thực, hiện tượng này xảy ra 23.608 lần với mức 256 và 8.692 lần với mức 512.

| Giới hạn | Nhãn dãy chuẩn, sai → đúng / đúng → sai | Phát lại một lượt cấp thực tế, sai → đúng / đúng → sai | Token suy luận thực đi thêm trung bình |
|---|---:|---:|---:|
| 256 | 23 / 9 | 618 / 349 | 206 |
| 512 | 566 / 255 | 905 / 427 | 402 |

Phát lại dùng cùng quy tắc dừng, làm tròn xuống điểm đã ghi và chấm đáp án của mô phỏng. Có 24.804 điểm phát lại được ở mỗi mức. Có 17 điểm không thu được đoạn tiếp theo có đáp án sử dụng được. Hai cách lập nhãn mô tả hai quyết định khác nhau.

Để kiểm tra tác dụng của nhãn, hai mô hình hồi quy dùng cùng thuật toán, cùng đặc trưng và cùng tập điểm hợp lệ. Mô hình thứ nhất học nhãn dãy chuẩn, mô hình thứ hai học thay đổi đúng/sai sau hành động phát lại. Đánh giá cả hai bằng kết quả hành động phát lại trên cùng seed.

| Giới hạn | Spearman khi học nhãn chuẩn | Spearman khi học nhãn hành động | Khoảng 95% cho chênh lệch |
|---|---:|---:|---:|
| 256 | 0,0154 | 0,0693 | +0,0326 đến +0,0782 |
| 512 | 0,0952 | 0,0988 | −0,0067 đến +0,0158 |

Ở mức 256, nhãn sát hành động tạo được tín hiệu tốt hơn, nhưng tương quan tuyệt đối vẫn thấp. Việc chuyển nhãn này phù hợp với mô hình phụ phục vụ cấp thêm một đoạn. Thước đo chính thức của bộ đa mức vẫn theo định nghĩa của kế hoạch.

## Hệ quả khi phải chọn câu

Với cùng khoảng 101 suất cấp thêm tối đa 512 token mỗi lượt, bộ đa mức mới xếp theo lợi ích dự đoán đạt 256,99 câu đúng, so với 254,47 của bộ đa mức đã bàn giao. Chênh lệch là +0,63 điểm phần trăm, khoảng 95% +0,03 tới +1,21. Bộ chuyên cho hàng chờ đã có đạt 259,71. So với bộ chuyên dụng, chênh lệch của bộ đa mức mới là −0,68 điểm, khoảng 95% −1,54 tới +0,14. Ba phương án dùng trung bình khoảng 343.700–343.830 token.

Ứng viên đa mức có trọng số và mã suy luận riêng trong thư mục runs/p2-multihorizon-prefix-study-20261127. Bản đóng gói đã được giải nén và đối chiếu đầu ra ở 32 trạng thái cho tám mức token. Bản đã bàn giao trước đó tiếp tục là đối chứng. Đây là nghiên cứu ở P2.
