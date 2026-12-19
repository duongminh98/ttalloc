# Kịch bản quay video demo Câu 5

**Thời lượng khoảng 4 phút.** Mở `demo/index.html` từ nhánh `main`. Giữ tab **Phát lại theo vòng**, seed 0 và **Câu 5**. Giữ demo ở chế độ bấm từng vòng khi thuyết minh. Sau mỗi thao tác, giữ màn hình đứng vài giây để người xem đọc hai thẻ dưới đề bài.

| Thời gian | Bấm ở đâu và chỉ gì trên màn hình | Lời thoại |
|---|---|---|
| 0:00–0:30 | Mở **Phát lại theo vòng**. Bấm **Câu 5** ở một trong hai cột. Chỉ vào đề bài và hai thẻ quyết định bên dưới. | “Đây là bản phát lại từ hai lượt chạy thật trên GPU. DEER và Phương pháp thích ứng cùng giải tám câu, với quỹ 25.569 token cho mỗi phương pháp. Em sẽ theo dõi Câu 5 và đối chiếu quyết định của hai bên sau từng vòng.” |
| 0:30–0:55 | Từ vòng 0, bấm **Vòng tiếp** một lần. Chỉ vào **Token xin thêm**, **Token được cấp** và dòng **Sinh … token**. | “Ở vòng đầu, cả hai cùng xin và được cấp tối đa 1.536 token cho Câu 5. DEER thực sinh 551 token, Phương pháp thích ứng sinh 599. Cả hai gặp mốc chuyển ý ‘Wait’. Số được cấp là hạn mức. Khi gặp mốc cắt, mô hình có thể sinh ít hơn.” |
| 0:55–1:15 | Kéo thanh **Vòng** tới **vòng 8**. Chỉ mốc **But** trong văn bản và hai thẻ vẫn hiện **Cấp tiếp**. | “Đến vòng 8, cả hai vẫn cấp tiếp cho Câu 5. Cả hai cùng gặp ‘But’, nhưng chuỗi đang ở hai vị trí khác nhau. Sau mốc cắt, mỗi phương pháp xét trạng thái lời giải mà chính nó vừa sinh.” |
| 1:15–1:50 | Bấm **Vòng tiếp** đến **vòng 9**. Chỉ thẻ DEER, rồi chỉ thẻ Phương pháp thích ứng. | “DEER thỏa điều kiện dừng ở trạng thái này. Quỹ còn cấp được đầu vòng là 5.922 token. DEER xin 0 token, chốt đáp án và bị chấm sai. Ở cùng số vòng, Câu 5 bên Phương pháp thích ứng vẫn muốn giải tiếp, xin và được cấp 1.024 token.” |
| 1:50–2:10 | Bấm **Vòng tiếp** đến **vòng 10**, dừng ngắn, rồi bấm lần nữa đến **vòng 11**. Chỉ trạng thái bên trái và số token bên phải. | “DEER giữ kết quả đã chấm ở vòng 9. Ở vòng 10 và 11, Phương pháp thích ứng tiếp tục cấp 1.024 token mỗi vòng. Câu 5 lần lượt sinh 306 và 274 token trước các mốc cắt tiếp theo.” |
| 2:10–2:55 | Bấm **Vòng tiếp** đến **vòng 12**. Chỉ **Quỹ có thể cấp đầu vòng**, **Hạng trong nhóm có điểm** và dòng Câu 2, Câu 5, Câu 3 trong bảng bên phải. | “Đầu vòng 12, còn 2.492 token có thể cấp. Câu 2, Câu 5 và Câu 3 đều xin 1.024 token. Phương pháp thích ứng xếp Câu 2 trước, Câu 5 thứ hai và Câu 3 thứ ba. Câu 5 nhận đủ 1.024 token, còn Câu 3 nhận 354. Sau khi được cấp, Câu 5 thực sinh 257 token rồi gặp mốc ‘Alternatively’.” |
| 2:55–3:20 | Bấm **Vòng tiếp** đến **vòng 13**. Chỉ **Đã dừng ở vòng 9 · Sai** bên DEER và **Chấm đáp án · Đúng** bên Phương pháp thích ứng. | “Ở vòng 13, Câu 5 bên Phương pháp thích ứng cũng thỏa điều kiện dừng. Lần này đáp án được chấm đúng. Hai lượt sinh đi qua các trạng thái khác nhau. Phần xếp ưu tiên ở vòng 12 giúp ta thấy vì sao Câu 5 được nhận đủ một đoạn khi quỹ chung đã chật.” |
| 3:20–3:40 | Mở **So sánh lô demo** và chỉ dòng **Câu 5**. | “Tổng cộng, DEER dùng 3.136 token suy luận cho Câu 5 và trả lời sai. Phương pháp thích ứng dùng 4.340 token suy luận và trả lời đúng. Đây là diễn biến của Câu 5 trong lô minh họa.” |
| 3:40–4:00 | Bấm **Kết quả 500 câu**. Chỉ hai ô độ chính xác trung bình. | “Trên 500 câu MATH-500 ở cùng quỹ 40%, độ chính xác trung bình qua ba seed là 77,67% với DEER và 81,93% với Phương pháp thích ứng, chênh 4,27 điểm phần trăm.” |

Nếu cần quay lại một đoạn, chọn **Câu 5** và mở **Vì sao hai bên quyết định khác nhau?**. Ba nút **Xem DEER dừng**, **Xem cấp token** và **Xem kết quả chấm** đưa thẳng đến các vòng 9, 12 và 13.

[Nguồn log GPU](../demo/replay-detail.js) · [Kết quả chạy thật trên MATH-500](ket-qua-e5-quy-40.md)
