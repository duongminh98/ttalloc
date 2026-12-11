# Phát lại GPU

Mở `index.html` hoặc chạy `python -m http.server --directory demo 4173` từ gốc dự án. Bản có sẵn phát lại thời gian GPU theo vòng và chọn được ba seed của thí nghiệm MATH-500 ở quỹ 40%. Bảng kết quả dùng số liệu đã xác minh của sáu lượt. Tệp mặc định chứa thống kê từng vòng và số tổng hợp, đã bỏ ID câu hỏi.

Để có đoạn văn bản, mốc chuyển ý, điểm ưu tiên và số token xin/cấp từng câu, ghi lô demo trên máy GPU đã có đầu vào xác thực và bộ ước lượng đã khóa.

```bash
ttalloc online run --exp configs/experiments/demo_gpu_replay.yaml --trace
python demo/export.py runs/<thu-muc-chay> /tmp/demo-replay.json --questions data/questions/val.jsonl
```

Mở `demo-replay.json` bằng nút **Mở log GPU**. Khi dùng Vast, job `p4_branch_val` nhận `TTALLOC_P4_DEMO_TRACE=1` để ghi lô tám câu và xuất tệp. Màn hình **Kết quả 500 câu** luôn dùng dữ liệu benchmark đi kèm.

Đóng gói bản mở sẵn log chi tiết bằng `python demo/package.py demo-replay.json ttalloc-demo-gpu.zip`. Giải nén ZIP và mở `index.html` để phát lại hai phương pháp. Bấm tên câu để đọc đề bài và theo dõi văn bản đã sinh. Ba nút mốc đưa giao diện tới lúc câu bị cắt đoạn, được cấp tiếp hoặc dừng giải. Mỗi cột hiện cả điểm cắt trước, hạn mức xin/cấp và trạng thái sau vòng. Mở **Vì sao hai bên quyết định khác nhau?** ở Câu 5 để xem giải thích và nhảy tới các vòng 9, 12 và 13.

[Luồng trình bày](../docs/ke-hoach-demo.md)
