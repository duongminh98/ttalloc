# Review P2b

- Phạm vi P2.T7–P2.T15, gồm bộ bảo vệ, Runner, mô phỏng, chính sách B2/M2/M3, hiệu chỉnh B2 và dựng lô. P2.T12 đã chuyển sang P5.T1.
- Dải rà soát `259b464` đến `0bbc986`, tính cả hai đầu. Các task nằm trong commit đầu tiên của kho và chưa có commit mốc riêng P2a. Báo cáo ghi nhận hành vi của `0bbc986` trước các sửa đổi song song.
- Kiểm thử CPU đạt 292/292, bỏ chọn 10 ca theo marker mặc định. Ruff và mypy đạt. Không chạy GPU trong đợt review CPU này.
- Lần vết tay khớp, chi tiết ở dưới.

| # | Mức | Tệp:dòng | Mô tả | Đề xuất sửa |
|---|---|---|---|---|
| 1 | blocker | `src/ttalloc/sim/run.py:111`, `src/ttalloc/controller/budget.py:51` | Lưới G1 thật sẽ dừng ở lô `easy100`, α = 0,2. Quỹ dự trữ 58.300 token với 100 câu, `b_min=512`, `c_ans_max=41` và `c_probe_max=30`. Có 7/200 lần rút thấp hơn ngưỡng, với ngân sách thấp nhất 52.443. Lần rút đầu tiên không khả thi có chỉ số 34, ngân sách 55.734 và nằm trong 50 lần dùng hiệu chỉnh. Runner báo `InfeasibleBudget`, khiến lệnh dừng trước khi ghi kết quả cuối. | Kiểm tra tính khả thi trước khi chạy lưới. Ghi rõ các ô thăm dò không khả thi theo quyết định có hồ sơ. Giữ đủ bốn mức α của toàn bộ `val` để xét G1. |
| 2 | blocker | `src/ttalloc/sim/run.py:29`, `src/ttalloc/sim/providers.py:82`, `src/ttalloc/estimator/train.py:108` | Tiến trình con gọi LightGBM sau khi tiến trình cha đã gọi OpenMP. Với 18 câu × 2 seed tổng hợp, bộ ước lượng mặc định đã lưu và nạp lại, bảng 160 dòng và bốn lần rút ở α = 0,4, một worker trả về đủ kết quả, bốn worker treo quá 30 giây. G1 mặc định có bốn worker và M2 cần dự đoán lại khi lệch dãy chuẩn. | Dùng đường dự đoán an toàn với nhiều tiến trình hoặc giới hạn LightGBM còn một luồng và kiểm thử lại luồng song song có fallback. Chạy một worker là cách tránh treo trên môi trường này. |
| 3 | blocker | `src/ttalloc/cli.py:750`, `src/ttalloc/sim/load.py:50` | I5. `table build --split test_main` gọi thẳng `load_env`. Với `sim run`, kiểm tra split chính bỏ sót `ref_split`, nên cấu hình `splits: [val]` và `ref_split: test_main` vẫn đọc log kiểm tra. | Chặn mọi đường đọc `test_*` ngoài điểm vào đã duyệt, gồm split tham chiếu và split đích của bảng. Kiểm bằng mock để không đọc dữ liệu kiểm tra thật. |
| 4 | blocker | `src/ttalloc/sim/load.py:43`, `src/ttalloc/sim/load.py:71`, `src/ttalloc/sim/table.py:26`, `src/ttalloc/cli.py:778` | I5 và tính truy xuất của M2. `estimator_path` có thể trỏ tới hiện vật bất kỳ và đường nạp không kiểm metadata về tập huấn luyện, mã băm log và cấu hình. Khóa bảng chỉ có tên thư mục bộ ước lượng và mã băm cấu hình log, nên có thể tái sử dụng dự đoán sau khi nội dung hiện vật hoặc log thay đổi. `summary.json` ghi mã băm log dưới khóa `estimator` và tên tập huấn luyện dưới khóa `estimator_dir`. | Kiểm provenance trước khi dùng hiện vật. Định danh nội dung bộ ước lượng và snapshot log khi tra bảng, ghi các định danh thực tế kèm split trong kết quả. |
| 5 | blocker | `src/ttalloc/context.py:81`, `src/ttalloc/sim/logged_source.py:23` | I9. Đổi `ModelCfg.think_end` từ `</think>` sang `<different>` vẫn cho mã `4c7298df1c40` dù tham số ảnh hưởng đến cách dừng và dựng câu trả lời. `load_logged` so mã trong `meta.json` nhưng không so mã của từng dòng trace. | Ràng buộc tham số dừng vào fingerprint tương thích, bác dòng có mã khác và có đường tương thích rõ ràng cho log Qwen3 đã xác minh. |
| 6 | blocker | `src/ttalloc/logging/validate.py:100`, `src/ttalloc/sim/env.py:71` | I8. Khi cắt toàn bộ điểm sau `start` trên trace tổng hợp dài 4.096 token, `validate_logs` vẫn cho 100% nhưng `next_event` báo thiếu sự kiện trong `(0, 256]`. Ngoài ra, `SimEnv` chỉ đòi một seed trở lên mỗi câu, có thể thu hẹp phân phối rút của G1 khi log chưa đủ 8 seed. Dữ liệu G1 kiểm tại review đủ seed và không có khoảng thiếu sự kiện. | Kiểm tra khoảng từ điểm cuối đến cuối chuỗi. Kiểm đúng miền cặp `(qid, seed)` của G1 trước khi rút. Báo lỗi theo khóa, vị trí và giới hạn. |
| 7 | blocker | `src/ttalloc/data/batches.py:46` | I6. Lô `mix` cấp RNG theo thứ tự chèn của `sources`, trong khi mã băm config sắp xếp khóa. Đảo thứ tự hai nguồn cho cùng mã `1c99d29c883e` và đổi cả ID lẫn seed của lần rút 0. G1 hiện dùng bốn lô độ khó và toàn bộ `val`. | Duyệt nguồn theo thứ tự chuẩn và kiểm cùng mã băm cho cùng mẫu khi đổi thứ tự các khóa YAML. |
| 8 | major | `tests/unit/test_p2_controller_policies.py:364`, `tests/unit/test_p2_sim_eval.py:281` | Nhánh `price` của test I4 chạy `CurveRhoProvider` với đường cong giữ nguyên từ dữ liệu đầy đủ. Nó kiểm M3, ngoại lệ có chủ đích của I4, và bỏ qua luồng M2 estimator/table. Test ghép cặp và tái lập mô phỏng đang dùng một worker. | Chạy test tiền tố với M2 qua cả tra bảng và dự đoán lại. Kiểm đầu ra mô phỏng nối tiếp và song song trên cùng lần rút với bộ ước lượng LightGBM. |
| 9 | major | `src/ttalloc/sim/table.py:64`, `src/ttalloc/sim/env.py:200` | Ca biên mục 8.1: nếu mọi câu tự kết thúc trước điểm quyết định đầu tiên, bảng có 0 dòng và 0 cột. M2 lỗi thiếu các cột q ngay khi dựng provider dù không cần dự đoán. Log `val` của G1 có 24.821 điểm dãy chuẩn nên không gặp lỗi này. | Tạo bảng rỗng có schema hoặc dùng bộ ước lượng trực tiếp khi bảng rỗng. Giữ test kết thúc sớm qua M2. |

## Kiểm tra bằng tay và dữ liệu thật

Với ba câu tổng hợp, B = 170, chi phí tối đa cho trả lời là 10, chi phí tối đa cho gợi là 5 và đoạn tối thiểu dài 40. Vòng 1 giữ 30 cho ba câu trả lời, còn 140 để cấp ba đoạn tối đa 45 token. Câu C kết thúc tự nhiên ở 30 token, chịu thêm 2 token lời nhắc trả lời và 8 token trả lời. Hai câu A và B mỗi câu dùng 40 token suy luận, 3 token lời nhắc gợi và 2 token gợi. Tổng sau vòng 1 là 130, còn 40, trong đó 20 dành cho hai câu trả lời. Vòng 2, A dừng vì vượt ngưỡng tin cậy, B dừng vì 20 token khả dụng dưới 45 token cần để cấp đoạn. Chi phí trả lời của A và B lần lượt là 4 + 6 và 4 + 4, đúng/sai lần lượt là 1 và 0. Runner ghi `[130, 148]`, ngân sách còn 22 và đúng một kết quả cho mỗi câu. Bản ghi gợi rỗng và trả lời không trích được của B vẫn tính đúng token và được chấm sai.

Bộ log Qwen3 `val` cục bộ khớp mã `4c7298df1c40` và có đủ 3.200 chuỗi, tám seed cho mỗi câu trong 400 câu. Duyệt được 24.821 điểm của dãy chuẩn. Khoảng lớn nhất từ điểm ghi cuối đến hết chuỗi là 256 token. Kiểm thử một yêu cầu tối thiểu 256 token từ mỗi điểm đã ghi không gặp thiếu sự kiện. Dữ liệu câu hỏi có 40 câu AMC 2023 và 72 câu MATH ở mỗi mức khó. Cả 200 lần rút trên toàn bộ `val` ở α = 0,2 đều có ngân sách vượt phần dự trữ, biên nhỏ nhất là 154.655 token. Đây là kiểm tra dữ liệu đầu vào và tính khả thi, chưa chạy lưới hoặc tính kết quả cổng.

Trên dữ liệu tổng hợp 500 câu × 8 seed, ba lần đo ở α = 0,5 cho B2 mất 0,034–0,038 giây mỗi lần rút. M3 mất 0,095–0,121 giây khi đã dựng đường cong, lần đầu gồm cả dựng đường cong mất 0,251 giây. Mục tiêu hiệu năng M2 chưa xác minh. Mỗi lần rút M2 đang dựng lại toàn bộ lookup từ DataFrame tại `sim/env.py:194` và `sim/providers.py:60`. Dùng lại chỉ mục bất biến theo môi trường để tránh lặp công việc trên các câu và seed ngoài lô.

## Checklist mục 8.2

- [ ] Khớp đặc tả và có ADR cho mọi sai khác. ADR-011 và ADR-012 ghi các sai khác về hiệu chỉnh B2 và cấp phát nhóm chưa có ρ. Còn các vấn đề trong bảng.
- [ ] Test bắt buộc kiểm đúng đối tượng. Test I4 của M2 và đường song song còn thiếu, xem mục 8.
- [x] Năm thành phần token khớp lần vết tay và test Runner. Các chi phí đọc từ log trong trường hợp tự kết thúc, dừng ở điểm và dừng ở điểm start.
- [ ] Các tham số liên quan phải có trong config và mã băm. `sim/tune.py:14` giữ ngưỡng, giới hạn vòng, dung sai và kích thước lưới dưới dạng hằng trong mã. Kích thước lưới đã có ADR-011. Còn lỗi fingerprint ở mục 5.
- [ ] Lô và seed dùng RNG có seed xác định. Thứ tự duyệt nguồn của `mix` cần chuẩn hóa, xem mục 7.
- [x] Đường mô phỏng và toàn bộ test CPU chạy được khi không có vLLM.
- [x] Lệnh mô phỏng tạo thư mục chạy mới qua cơ chế chung.
- [ ] Kỷ luật tập kiểm tra còn hai lối vào ngoài `eval-test`, xem mục 3.
- [x] A2 được dùng chung giữa dãy chuẩn và replay. A5, A7, A8 và A9 có đường dùng chung trong mô phỏng và chạy thật.
- [ ] Lỗi thiếu sự kiện nêu khóa và khoảng token. Lỗi thiếu seed, fingerprint và provenance cần nêu đủ thông tin để xử lý trước khi chạy.

Kết luận trên commit trước sửa **chưa đạt**. Lưới G1 mặc định gặp ô `easy100` không khả thi trên log thật và M2 trên bốn worker có thể treo. Các bất biến nêu trên cần được kiểm tra lại sau khi sửa.

## Kiểm tra lại các bản sửa

- Mục 1. Kiểm tra preflight bằng 200 lần rút thật cho `val/easy100`, α = 0,2, ghi vào thư mục tạm. `skipped_cells` ghi đúng 7 lần thiếu, bắt đầu ở lần 34 (thiếu 2.566 token) và nhiều nhất ở lần 67 (thiếu 5.857 token). Cả ô được bỏ qua trước hiệu chỉnh hoặc chạy phương pháp. Bốn mức α trên toàn bộ `val` giữ nguyên. ADR-024 ghi quyết định cho ô thăm dò.
- Mục 2. Dùng lại ca LightGBM đã lưu và nạp lại với bảng 160 dòng. Cả cấu hình một và bốn worker trả đủ bốn lần rút, giống nhau về câu trả lời, năm loại chi phí và ngân sách.
- Mục 3. `table build` chặn split đích ngoài `train`/`val`. Bộ đọc tham chiếu yêu cầu `ref_split=val` trước khi đọc. Đối chiếu mã, không đọc tập kiểm tra thật.
- Mục 4. Loader đối chiếu metadata bộ ước lượng với tập train và cấu hình. Khóa bảng, báo cáo E1 và kết quả mô phỏng dùng cùng digest nội dung hiện vật. Cổng G1 đối chiếu các digest đó. Phép thử với hai bản cùng manifest và khác bytes ở một phần Parquet cho hai fingerprint checkpoint khác nhau.
- Mục 5. Config thật vẫn nhận fingerprint `4c7298df1c40`. Đổi cấu hình `think_end` đổi fingerprint. Loader kiểm mã băm trong từng dòng trace.
- Mục 6. Validator kiểm khoảng từ điểm cuối đến hết chuỗi. Cấu hình G1 yêu cầu đúng tám seed cho mỗi câu `val`.
- Mục 7. `mix` duyệt khóa nguồn đã sắp xếp, khớp cách mã hóa config.
- Mục 8. Kiểm độc lập qua M2 LightGBM và bảng. Đổi nhãn trả lời và độ tự tin gợi sau điểm dãy chuẩn đầu tiên không làm đổi quyết định, ρ hoặc h* đầu tiên với 18 câu ở α = 0,4 và 0,6. Ca α = 0,4 có tám lượt dự đoán lại ở mỗi lần chạy.
- Mục 9. Với 12 câu × 2 seed chỉ có điểm start và chuỗi tự kết thúc ở 30 token, M2 đã trả đủ 12 kết quả sau khi dùng trực tiếp bộ ước lượng khi bảng rỗng.

Kiểm thử chọn lọc P2b và logger đạt 63/63 với hai ca G2 bỏ chọn. Ruff và mypy đạt. Ở lượt chạy toàn bộ trên bản sửa trung gian, 293 ca đạt, một ca P2c của G2 chưa khớp giới hạn split mới và 10 ca bỏ chọn.

Kết luận kiểm tra lại **đạt** cho các lỗi P2b đã ghi nhận. Các ca lỗi đã tái hiện đều qua kiểm tra lại, gồm lô G1 thiếu ngân sách, LightGBM đa tiến trình và mô phỏng M2 khi mọi câu kết thúc sớm. Lưới G1 và kiểm tra GPU chưa chạy trong review này.
