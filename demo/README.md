# Phát lại GPU

Sau khi pull `main`, mở `demo/index.html`. Trang nạp sẵn log GPU ở quỹ 40% của DEER và Phương pháp thích ứng trên cùng tám câu, kèm nguyên văn đề bài, đoạn sinh và quyết định cấp token theo vòng. Demo mở ở **Câu 5** với mục **Vì sao hai bên quyết định khác nhau?** ngay dưới đề. Tab **Kết quả 500 câu** dùng số liệu đã xác minh của sáu lượt GPU.

Khi quay demo, dùng **Vòng tiếp** để đi từng vòng và bấm vào tên câu trong một trong hai cột. Hai thẻ dưới đề bài hiển thị quyết định của cùng câu ở vòng hiện tại, cùng lý do được ghi, token xin/cấp, điểm ưu tiên nếu có và kết quả sinh hoặc chấm.

Mở **So sánh lô demo** để xem kết quả từng câu, vòng dừng và token suy luận của hai phương pháp. Bấm ô đúng/sai để tua trực tiếp đến vòng câu được chấm.

Để ghi một log khác, chạy trên máy GPU đã có đầu vào xác thực và bộ ước lượng đã khóa.

```bash
ttalloc online run --exp configs/experiments/demo_gpu_replay.yaml --trace
python demo/export.py runs/<thu-muc-chay> /tmp/demo-replay.json --questions data/questions/val.jsonl
```

Mở `demo-replay.json` bằng nút **Mở log GPU**. Khi dùng Vast, job `p4_branch_val` nhận `TTALLOC_P4_DEMO_TRACE=1` để ghi lô tám câu và xuất tệp. Màn hình **Kết quả 500 câu** luôn dùng dữ liệu benchmark đi kèm.

Đóng gói bản mở sẵn log chi tiết bằng `python demo/package.py demo-replay.json ttalloc-demo-gpu.zip`. Giải nén ZIP và mở `index.html` để phát lại hai phương pháp. Bấm tên câu để đọc đề bài và theo dõi văn bản đã sinh. Ba nút mốc đưa giao diện tới lúc câu bị cắt đoạn, được cấp tiếp hoặc dừng giải. Mỗi cột hiện cả điểm cắt trước, hạn mức xin/cấp và trạng thái sau vòng. Mở **Vì sao hai bên quyết định khác nhau?** ở Câu 5 để xem giải thích và nhảy tới các vòng 9, 12 và 13.

[Thứ tự quay](../docs/ke-hoach-demo.md) · [Kịch bản lời thoại và bảng tra 8 câu](../docs/kich-ban-quay-demo-cau-5.md)
