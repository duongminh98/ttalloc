# Kiểm tra cách dành quỹ cấp tiếp ở P2

Phép thử chính dùng 400 câu xác thực và 200 lượt ghép cặp ở trần 20% chi phí giải đầy đủ. Sau lượt đầu có hạn mức chung, giữ đủ quỹ cho khoảng một nửa hàng chờ, trung bình 100,715 suất. Mỗi suất cấp tối đa 512 token. Bộ ước lượng đã học xác suất sai thành đúng từ kết quả phát lại của hành động cấp 512 token. FIFO và bộ ước lượng có cùng số suất ở mỗi lượt. Khi so với DEER, đặt trần DEER ở từng lượt bằng chi phí thực dùng của cách dành quỹ có bộ ước lượng, rồi hiệu chỉnh hạn mức DEER trên chi tiêu của 50 lượt đầu.

| Cách phân bổ | Câu đúng trên 400 | Token thực dùng |
|---|---:|---:|
| Chọn theo thứ tự đến | 253,480 | 344.018 |
| Chọn theo bộ ước lượng | 261,215 | 343.540 |
| DEER hiệu chỉnh theo mức chi tiêu | 258,185 | 343.320 |

So với thứ tự đến, bộ ước lượng tăng 7,735 câu đúng, tương ứng +1,93 điểm phần trăm, khoảng tin cậy 97,5% từ +0,73 tới +3,16 điểm. Trong mỗi lượt, số lần sai thành đúng tăng từ 21,73 lên 29,60 và số lần đúng thành sai tăng từ 2,24 lên 2,38. So với DEER, lợi thế là 3,030 câu, tương ứng +0,76 điểm, với khoảng từ −0,50 tới +2,04 điểm. Hai khoảng dùng bootstrap theo câu hỏi và hiệu chỉnh cho hai so sánh chính. Mốc thăm dò để cân nhắc chuyển pha là hiệu ứng quan sát ít nhất +2 điểm so với DEER và cả hai cận dưới dương. Phép thử chưa đạt mốc này.

Trong phép đối chiếu bổ sung, cấp lần lượt tới khi hết quỹ hoặc hết hàng chờ ở cùng trần 387.855 token. Cách dùng bộ ước lượng đạt 271,645 câu đúng, thứ tự đến đạt 271,110 và DEER đạt 270,445. Chi tiêu lần lượt là 387.252, 387.259 và 387.647 token. So với DEER, chênh lệch là +0,30 điểm phần trăm, khoảng 95% từ −0,36 tới +0,99 điểm. Ở phép đối chiếu này, số suất thực cấp có thể khác nhau.

Kết quả xác lập giá trị của bộ ước lượng khi phải chọn giữa các câu chờ trong điều kiện khan hiếm suất trên tập xác thực. Để tuyên bố phương pháp tổng thể vượt DEER cần thêm bằng chứng. Tập xác thực đã được dùng qua nhiều vòng nghiên cứu. Kết quả hiện tại hỗ trợ việc kết thúc thăm dò với kết luận có giới hạn và quyết định lại mục tiêu của P3.

Mã phát lại và kết quả ghép cặp nằm trong `runs/p2-reserved-budget-check-20261127/`.
