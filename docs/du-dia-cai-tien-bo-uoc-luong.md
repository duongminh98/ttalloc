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

## Kiểm tra chuyển sang quyết định cấp suất trong hàng chờ

Từ 1.000 câu huấn luyện, có 39.829 điểm trên dãy chuẩn phát lại được ở mỗi hạn mức. Với từng hạn mức, hai bộ phân loại dùng cùng đặc trưng tiền tố, điểm xuất phát, thuật toán và tham số. Cả hai xếp hạng theo xác suất chuyển từ sai thành đúng. Một bộ học nhãn từ dãy chuẩn, bộ còn lại học kết quả của chính lượt cấp thêm. Đối chứng chuyên cho hàng chờ học từ 2.347 trạng thái đã chạm hạn mức. Ở mức 256, bộ chuyên dụng được huấn luyện với nhãn 256; ở mức 512, dùng trọng số đã bàn giao.

Với 200 lần rút ghép cặp trên 400 câu xác thực, mỗi cách nhận cùng số suất trong mỗi lần rút, trung bình 100,715 suất. Tổng sau đây gồm cả các câu đã đúng trước lúc phân bổ.

| Hạn mức một lượt cấp | Học nhãn dãy chuẩn | Học nhãn phát lại | Bộ chuyên cho hàng chờ | Trung bình hai điểm phát lại và chuyên dụng |
|---|---:|---:|---:|---:|
| 256 token | 246,12 | 253,16 | 252,51 | 253,09 |
| 512 token | 258,94 | 261,22 | 259,71 | 260,77 |

Giữa hai bộ dùng chung tập điểm xuất phát, đổi nhãn giúp tăng 7,04 câu đúng ở mức 256, khoảng 95% +3,73 đến +10,56 câu trên 400. Ở mức 512, mức tăng là 2,28 câu, khoảng 95% +0,83 đến +3,78. Với bộ chuyên cho hàng chờ làm đối chứng, mức tăng của bộ học nhãn phát lại lần lượt là 0,65 và 1,51 câu. Khoảng 95% tương ứng là −0,64 đến +2,01 và −1,13 đến +4,02. Trong so sánh ở mức 512, số câu sai thành đúng tăng từ 27,66 lên 29,60 và số câu đúng thành sai tăng từ 1,95 lên 2,38 mỗi lượt 400 câu. Khác biệt về hạn mức giữa hai dòng bảng cũng dẫn tới khác biệt về số token thực dùng.

Trong phân tích độ nhạy, khi cấp suất cho 25%, 50% và 75% hàng chờ ở mức 512, phối hợp hai điểm với trọng số bằng nhau làm thay đổi số câu đúng so với bộ chuyên dụng lần lượt −0,09, +1,06 và +1,82 trên 400. Ở mức 256, các chênh lệch tương ứng là +0,53, +0,58 và +0,21. Các so sánh phụ này chưa hiệu chỉnh cho nhiều phép thử. Chưa có cơ sở chọn một tỷ lệ cấp suất tối ưu từ các kết quả đó.

Khi bỏ giới hạn số suất và cấp theo thứ tự ưu tiên cho tới khi hết quỹ hoặc hết hàng chờ, hai bộ cùng dùng hạn mức 512 và trần 387.855 token. Bộ học nhãn phát lại đạt 271,65 câu đúng, bộ chuyên dụng đạt 271,30. Số token thực dùng lần lượt là 387.252 và 387.251. Chênh lệch +0,35 câu trên 400 có khoảng 95% từ −0,01 tới +0,76. Việc khớp nhãn với hành động cải thiện rõ khi so trên cùng dữ liệu huấn luyện, còn lợi thế đầu cuối so với bộ chuyên dụng nhỏ và cần xác nhận độc lập.
