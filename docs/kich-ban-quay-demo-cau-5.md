# Kịch bản quay video demo lô tám câu

**Thời lượng khoảng 5 phút.** Mở `demo/index.html` từ nhánh `main`. Giữ tab **Phát lại theo vòng**, seed 0 và **Câu 5**. Giữ demo ở chế độ bấm từng vòng khi thuyết minh. Sau mỗi thao tác, giữ màn hình đứng vài giây để người xem đọc hai thẻ dưới đề bài.

| Thời gian | Bấm ở đâu và chỉ gì trên màn hình | Lời thoại |
|---|---|---|
| 0:00–0:30 | Mở **Phát lại theo vòng**. Bấm **Câu 5** ở một trong hai cột. Chỉ vào đề bài và hai thẻ quyết định bên dưới. | “Đây là bản phát lại từ hai lượt chạy thật trên GPU. DEER và Phương pháp thích ứng cùng giải tám câu, với quỹ 25.569 token cho mỗi phương pháp. Em sẽ theo dõi Câu 5 và đối chiếu quyết định của hai bên sau từng vòng.” |
| 0:30–0:55 | Từ vòng 0, bấm **Vòng tiếp** một lần. Chỉ vào **Token xin thêm**, **Token được cấp** và dòng **Sinh … token**. | “Ở vòng đầu, cả hai cùng xin và được cấp tối đa 1.536 token cho Câu 5. DEER thực sinh 551 token, Phương pháp thích ứng sinh 599. Cả hai gặp mốc chuyển ý ‘Wait’. Số được cấp là hạn mức. Khi gặp mốc cắt, mô hình có thể sinh ít hơn.” |
| 0:55–1:15 | Kéo thanh **Vòng** tới **vòng 8**. Chỉ mốc **But** trong văn bản và hai thẻ vẫn hiện **Cấp tiếp**. | “Đến vòng 8, cả hai vẫn cấp tiếp cho Câu 5. Cả hai cùng gặp ‘But’, nhưng chuỗi đang ở hai vị trí khác nhau. Sau mốc cắt, mỗi phương pháp xét trạng thái lời giải mà chính nó vừa sinh.” |
| 1:15–1:50 | Bấm **Vòng tiếp** đến **vòng 9**. Chỉ thẻ DEER, rồi chỉ thẻ Phương pháp thích ứng. | “Hai phương pháp dùng cùng quy tắc dừng. Ở vòng 9, lời giải của DEER thỏa điều kiện dừng dù quỹ vẫn còn 5.922 token có thể cấp. DEER chốt đáp án sai. Lời giải của Phương pháp thích ứng ở vòng này vẫn cần giải tiếp, nên câu được cấp 1.024 token.” |
| 1:50–2:10 | Bấm **Vòng tiếp** đến **vòng 10**, dừng ngắn, rồi bấm lần nữa đến **vòng 11**. Chỉ trạng thái bên trái và số token bên phải. | “DEER giữ kết quả đã chấm ở vòng 9. Ở vòng 10 và 11, Phương pháp thích ứng tiếp tục cấp 1.024 token mỗi vòng. Câu 5 lần lượt sinh 306 và 274 token trước các mốc cắt tiếp theo.” |
| 2:10–2:55 | Bấm **Vòng tiếp** đến **vòng 12**. Chỉ **Quỹ có thể cấp đầu vòng**, **Hạng trong nhóm có điểm** và dòng Câu 2, Câu 5, Câu 3 trong bảng bên phải. | “Đầu vòng 12, phần quỹ có thể cấp là 2.492 token, còn ba câu mỗi câu xin 1.024 token. Khi thiếu quỹ, Phương pháp thích ứng xếp ưu tiên các câu muốn giải tiếp. Câu 2 đứng đầu, Câu 5 thứ hai và Câu 3 thứ ba. Câu 5 nhận đủ 1.024 token, còn Câu 3 nhận 354. Sau khi được cấp, Câu 5 thực sinh 257 token rồi gặp mốc ‘Alternatively’.” |
| 2:55–3:20 | Bấm **Vòng tiếp** đến **vòng 13**. Chỉ **Đã dừng ở vòng 9 · Sai** bên DEER và **Chấm đáp án · Đúng** bên Phương pháp thích ứng. | “Ở vòng 13, Câu 5 bên Phương pháp thích ứng cũng thỏa điều kiện dừng. Lần này đáp án được chấm đúng. Hai lượt sinh đi qua các trạng thái khác nhau. Phần xếp ưu tiên ở vòng 12 giúp ta thấy vì sao Câu 5 được nhận đủ một đoạn khi quỹ chung đã chật.” |
| 3:20–3:40 | Mở **So sánh lô demo** và chỉ dòng **Câu 5**. | “Với Câu 5, DEER dùng 3.136 token suy luận và trả lời sai. Phương pháp thích ứng dùng 4.340 token và trả lời đúng. Tính cả lô minh họa, DEER đúng 4 trên 8 câu, còn Phương pháp thích ứng đúng 6 trên 8.” |
| 3:40–4:10 | Trong **So sánh lô demo**, bấm ô **Đúng · Vòng 7** của Phương pháp thích ứng ở Câu 4. Sau đó bấm ô **Sai · Vòng 12** của DEER ở cùng dòng. | “Với Câu 4, Phương pháp thích ứng chốt đúng ở vòng 7 sau 2.946 token suy luận. DEER tiếp tục đến vòng 12, dừng vì thiếu quỹ và chốt sai sau 4.916 token. Trong lô này, Câu 4 đúng với ít token suy luận hơn.” |
| 4:10–4:35 | Quay lại **So sánh lô demo**. Ở dòng **Câu 3**, bấm **Sai · Vòng 14** của Phương pháp thích ứng. Chỉ kết quả hai bên và số token trong bảng. | “Ở Câu 3, cả hai đều sai. Phương pháp thích ứng dùng thêm 1.996 token suy luận và dừng ở vòng 14 vì thiếu quỹ. Đây là ví dụ một câu được suy luận thêm mà kết quả cuối vẫn sai.” |
| 4:35–4:55 | Bấm **Kết quả 500 câu**. Chỉ hai ô độ chính xác trung bình. | “Trên 500 câu MATH-500 ở cùng quỹ 40%, độ chính xác trung bình qua ba seed là 77,67% với DEER và 81,93% với Phương pháp thích ứng, chênh 4,27 điểm phần trăm.” |

Nếu cần quay lại một đoạn, chọn **Câu 5** và mở **Vì sao hai bên quyết định khác nhau?**. Ba nút **Xem DEER dừng**, **Xem cấp token** và **Xem kết quả chấm** đưa thẳng đến các vòng 9, 12 và 13.

## Tra nhanh cả tám câu

Số trong bảng là **vòng chốt đáp án** và **token suy luận**. Bấm vào ô kết quả tương ứng trong **So sánh lô demo** để tua tới vòng đó.

| Câu | DEER | Phương pháp thích ứng |
|---|---|---|
| 1 | Đúng · Vòng 2 · 749 | Đúng · Vòng 2 · 749 |
| 2 | Sai · Vòng 12 · 8.142 | Sai · Vòng 16 · 7.484 |
| 3 | Sai · Vòng 12 · 5.024 | Sai · Vòng 14 · 7.020 |
| 4 | Sai · Vòng 12 · 4.916 | Đúng · Vòng 7 · 2.946 |
| 5 | Sai · Vòng 9 · 3.136 | Đúng · Vòng 13 · 4.340 |
| 6 | Đúng · Vòng 2 · 700 | Đúng · Vòng 2 · 528 |
| 7 | Đúng · Vòng 3 · 1.154 | Đúng · Vòng 2 · 933 |
| 8 | Đúng · Vòng 2 · 563 | Đúng · Vòng 2 · 677 |

Nếu chỉ còn vài giây ở bảng tổng hợp, có thể nói “Cả hai cùng đúng ở Câu 1, 6, 7 và 8, cùng sai ở Câu 2 và 3. Chênh lệch của lô nằm ở Câu 4 và 5, nên kết quả chung là 4/8 với DEER và 6/8 với Phương pháp thích ứng.”

[Nguồn log GPU](../demo/replay-detail.js) · [Kết quả chạy thật trên MATH-500](ket-qua-e5-quy-40.md)
