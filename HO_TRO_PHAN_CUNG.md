# Mức hỗ trợ phần cứng của SynVec

SynVec chạy trên lõi tính của [SynBit](https://github.com/lightesis-labs/SynBit), nên **phần cứng hỗ trợ được quyết định bởi SynBit**. Bảng mức hỗ trợ (A, B, C, D) và cách thêm một loại máy nằm ở tài liệu `docs/HO_TRO_PHAN_CUNG.md` của SynBit. Tài liệu này chỉ ghi phần riêng của SynVec.

## Đã kiểm chứng (cập nhật 2026-12-14)

| Loại máy | Đường chạy | Ghi chú |
|---|---|---|
| x86-64, Windows, NVIDIA RTX 4070 | card | Máy phát triển; mọi số đo trong `results_*.json` lấy ở đây |
| x86-64, không dùng card | CPU (`SYNVEC_TEST_GPU=none`) | Kết quả giống hệt đường card; chậm hơn |
| x86-64, Linux trong container (Docker Desktop trên Windows), RTX 4070 hoặc không card | card, CPU | 78 kiểm thử đạt; `docker compose` và `pip install` chạy được. **Chưa thử** trên máy Linux thật |
| ARM, Jetson, card AMD/Intel, macOS | | **Chưa thử.** Chưa nói được là chạy được |

Phần tìm theo văn bản (nhúng và xếp hạng lại bằng mô hình) cần thêm PyTorch và mô hình tải sẵn; mức hỗ trợ của nó đi theo PyTorch trên máy đó, chưa được kiểm chứng riêng ngoài máy phát triển. Chưa đo bộ nhớ thấp, điện năng hay thời gian khởi động trên máy nhỏ.

## Thêm máy của bạn

1. Làm theo hướng dẫn "Thêm một loại máy" của SynBit để lõi chạy đạt.
2. Chạy kiểm thử của SynVec: `python -m unittest discover -s tests` (có card) hoặc đặt `SYNVEC_TEST_GPU=none` (chỉ CPU).
3. Gửi bản ghi theo mẫu của SynBit, thêm số kiểm thử đạt/bỏ qua/lỗi của SynVec. Nếu có lỗi, gửi nguyên văn dù chưa sửa được.
