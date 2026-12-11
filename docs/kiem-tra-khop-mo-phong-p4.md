# Kiểm tra mô phỏng và sinh trực tiếp

## Điểm dừng trong mô phỏng

Bộ ước lượng học từ các trạng thái đã ghi khi mô hình giải bài. Khi chạy trực tiếp, bộ điều khiển có thể yêu cầu dừng ở một vị trí mà log của lượt giải chưa lưu đáp án thăm dò. Với lượt sinh hết hạn mức đoạn, trình mô phỏng chọn điểm đã lưu gần nhất từ phía trước. Khi sinh trực tiếp, mô hình có thể sử dụng hết hạn mức đoạn và trả lời từ trạng thái tại điểm dừng đó. Hai nguồn vì vậy có thể cung cấp trạng thái khác nhau cho cùng một quyết định cấp token.

Một phép kiểm thử có kiểm soát dùng chuỗi token cố định, với các điểm đã lưu ở 139 và 173. Yêu cầu sinh tối đa 171 token tạo kết quả sau.

| Cách chạy | Vị trí dùng để trả lời | Kết quả chấm |
|---|---:|---|
| Mô phỏng từ điểm đã lưu | 139 | Sai |
| Sinh theo chuỗi token cố định tới giới hạn yêu cầu | 171 | Đúng |

Đây là ví dụ kiểm thử trên CPU. Phép đo tiếp theo dùng 64 câu xác thực, quỹ 40% tương ứng 145.341 token mỗi lô, và 50 lần rút seed từ log mô phỏng. Hai phương pháp dùng hạn mức theo câu 19.459 token và tối đa 52 câu hoạt động đồng thời, khớp cấu hình của lượt sinh trực tiếp. Với mỗi đoạn kết thúc vì hết hạn mức, phép đo lấy số token cấp cho đoạn trừ số token trình mô phỏng thực sự tiến tới. Các đoạn dừng do mốc hoặc do mô hình kết thúc tự nhiên nằm ngoài mẫu số.

| Phương pháp | Đoạn hết hạn mức | Đoạn có điểm dừng sớm hơn giới hạn | Trung vị chênh lệch khi có lệch | Phân vị 90 khi có lệch |
|---|---:|---:|---:|---:|
| DEER | 1.696 | 906 (53,42%) | 83 token | 164 token |
| Phương pháp thích ứng | 1.296 | 479 (36,96%) | 83 token | 127 token |

Phép đo cho thấy mức chênh lệch của lưới điểm lưu phụ thuộc vào cách mỗi phương pháp yêu cầu cấp đoạn. Để xác định ảnh hưởng lên độ chính xác, cần chấm đáp án khi mô hình thực sự sinh đến các điểm dừng do bộ điều khiển chọn. Bảng này định lượng phần làm tròn điểm dừng trong mô phỏng. Khoảng cách tối thiểu giữa các mốc chuyển ý của log và của sinh trực tiếp cũng có thể khác nhau. Sinh trực tiếp lấy mẫu chuỗi mới, ngay cả khi so các lượt có cùng nhãn seed. Phép đo thời gian, thời gian chờ đồng bộ và hiệu ứng bộ nhớ đệm KV cần thực hiện trên GPU.

[Nguồn mô phỏng từ log](../src/ttalloc/sim/logged_source.py) · [Nguồn sinh trực tiếp](../src/ttalloc/engine/live_source.py) · [Cấu hình 64 câu ở quỹ 40%](../configs/experiments/p4_branch_val_pilot.yaml)

## Thăm dò sinh trực tiếp

Hai phương pháp được chạy trên cùng 64 câu xác thực với seed 0, tối đa 52 câu hoạt động đồng thời, quỹ 145.341 token mỗi phương pháp và cùng hạn mức theo câu. Phương pháp thích ứng dùng đúng các tham số và tệp mô hình đã khóa ở P3/P5. Mô phỏng đối chiếu dùng cùng thứ tự câu, hạn mức và số câu hoạt động đồng thời. Hai lượt chạy đặt lại prefix cache trước khi đo.

| Phương pháp | Đúng khi sinh trực tiếp | Đúng khi mô phỏng cùng seed | Độ chính xác trung bình của 50 lần mô phỏng | Token dùng khi sinh trực tiếp | Thời gian xử lý lô |
|---|---:|---:|---:|---:|---:|
| DEER | 53/64 (82,81%) | 47/64 (73,44%) | 80,91% | 144.947 | 276,2 giây |
| Phương pháp thích ứng | 55/64 (85,94%) | 48/64 (75,00%) | 80,69% | 145.292 | 301,6 giây |

So với phát lại seed 0, DEER có 8 câu đổi từ sai sang đúng và 2 câu đổi từ đúng sang sai khi sinh trực tiếp. Với Phương pháp thích ứng, các số tương ứng là 8 và 1. So trực tiếp hai phương pháp trên GPU, Phương pháp thích ứng đúng riêng 5 câu, DEER đúng riêng 3 câu. Chênh lệch ròng là 2 câu (3,13 điểm phần trăm) với thêm 345 token trong cùng quỹ.

Phương pháp thích ứng xếp hạng 26 lượt câu trong 7 vòng, tổng cộng 0,10 giây cho riêng bước xếp hạng. Lô dùng Phương pháp thích ứng mất thêm 25,4 giây, trong đó thời gian sinh đoạn tăng khoảng 25,3 giây. Số vòng xử lý là 22 so với 15 ở DEER. Thứ tự chạy và quá trình khởi tạo kernel có thể ảnh hưởng đến phép đo thời gian một seed.

Lượt thử xác nhận bộ ước lượng được gọi khi chạy trên GPU, hai phương pháp tuân thủ quỹ và kết quả có thể đổi ở từng câu so với phát lại. Độ chênh quan sát được gộp nhiều nguồn sai khác. Phạm vi kết luận là một seed trên 64 câu xác thực ở quỹ 40%. Đánh giá E5 và cổng G3 dùng lưới riêng với ba seed theo kế hoạch.

Dữ liệu kiểm tra gồm 128 dòng kết quả trực tiếp, 100 dòng mô phỏng và thời gian theo vòng, lưu tại `runs/20261208-131657_online-p4_branch_val_pilot_36ee01c15842/` trong kho dữ liệu riêng của dự án, revision `9512ecc66fac5172d38be2bbadc2bdc50e763085`. [Cấu hình đối chiếu E5](../configs/experiments/e5_branch_priority.yaml) · [Tiêu chí G3 trong kế hoạch](PLAN.md#74-cổng-quyết-định)
