# Dữ liệu nên lưu nóng hay tham chiếu từ SSD? (SynVec làm bộ nhớ cho AI agent)

Ngày 2026-12-13. Phần "đã đo" có số liệu và cách chạy lại; phần "suy luận" là đề xuất chưa đo, ghi rõ để kiểm tra sau.

## 1. Trả lời ngắn

Không chọn một trong hai. Chia **ba tầng**, và quy tắc chính là **đường tìm kiếm bình thường không bao giờ chạm SSD**:

| Tầng | Chứa gì | Vai trò |
|---|---|---|
| **Nóng — card (12 GB)** | cột vector 8 bit, cột bảng để lọc, đánh dấu xoá/phiên bản, các phần tách sẵn theo namespace đang dùng | quét và chọn ứng viên: ~2,4 ms cho 1 triệu vector |
| **Ấm — RAM (48 GB trên máy này)** | bản float32 để xếp lại 50 ứng viên, nội dung văn bản gần đây, cache kết quả/embedding | xếp lại chính xác: ~0,2 ms |
| **Lạnh — SSD** | kho gốc (SQLite), ảnh chụp cột 8 bit để khởi động nhanh, nội dung cũ/ít dùng, namespace ít được hỏi | bền vững, khôi phục, và chứa phần không vừa card/RAM |

"Tham chiếu từ SSD" chỉ nên dùng cho **nội dung** (đoạn văn, tài liệu gốc) và cho **namespace nguội**; không dùng cho bước xếp lại hay quét.

## 2. Số liệu đã đo (SSD thật, bỏ bộ nhớ đệm của hệ điều hành)

Chương trình `ssd_tier.py`, kết quả `results_ssd_tier.json`. Ổ WD Blue SN570 1 TB (NVMe, ổ chứa dữ liệu), Windows 11 26300, RAM 47,7 GB, Python 3.14.5. Mở tệp với cờ không đệm, nên mỗi lần đọc xuống đĩa thật. 1 triệu vector Cohere float32 768 chiều (3,07 GB, mỗi hàng 3.072 byte), 200 truy vấn × 50 hàng ngẫu nhiên, hạt giống 2026. Card/ổ dùng chung với agent khác nên số nhiễu; kết quả đọc nguội được kiểm khớp từng byte với bản trong RAM.

| Việc | Kết quả |
|---|---|
| Đọc tuần tự cả 3,07 GB từ SSD | 1,09 s ≈ **2,8 GB/s** |
| Lấy 50 hàng ngẫu nhiên để xếp lại, từ SSD, 1 luồng | p50 **7,2 ms**, p95 9,0, p99 10,8 |
| Cùng việc, 2 / 4 / 8 luồng song song | tổng chỉ **~140–150 truy vấn/s** bất kể số luồng (p50 13 / 29 / 57 ms) |
| Cùng việc, từ RAM (bộ nhớ đệm đã nóng) | p50 **0,20 ms**, p99 0,45 |

So với các số đã có: quét 1 triệu vector trên card 2,4 ms; nhiều agent cùng hỏi ~700 truy vấn/s ([GHI_VA_TIM_VECTOR.md](GHI_VA_TIM_VECTOR.md)). Nghĩa là:

- Xếp lại từ SSD tốn **7 ms**, gấp ~3 lần chính bước quét, và chặn tổng thông lượng ở ~150 truy vấn/s (so ~700). Từ RAM chỉ 0,2 ms. **Bản float32 để xếp lại phải ở RAM.**
- Đọc cả cột 8 bit (768 MB cho 1 triệu vector) từ SSD chỉ ~0,3 s tính theo tốc độ trên (chưa đo trực tiếp, chưa gồm tải lên card), so với **5–21 s dựng lại từ vector** ([results_compaction.json](results_compaction.json)). Vậy nên **lưu ảnh chụp cột 8 bit trên SSD** để khởi động nguội, thay vì lượng tử hoá lại.

Lưu ý khi đọc số: tổng ~150 truy vấn/s ở nhiều luồng có thể do cách đọc của chương trình đo (đọc đồng bộ, mỗi lần một hàng), không hẳn là giới hạn của ổ; chưa thử đọc không đồng bộ nhiều yêu cầu cùng lúc. Kết luận "để bước xếp lại ở RAM" vẫn đúng vì RAM nhanh hơn 35 lần ở độ trễ.

## 3. Vừa vặn bao nhiêu (tính từ kích thước, chưa phải đo mới)

Mỗi vector 768 chiều: 768 byte (8 bit) hoặc 3.072 byte (float32).

| Số vector | 8 bit | float32 | Vừa card 12 GB? | Vừa RAM 48 GB? |
|---|---|---|---|---|
| 1 triệu | 0,77 GB | 3,1 GB | có | có |
| 10 triệu | 7,7 GB | 31 GB | 8 bit có (còn ~4 GB cho phần khác) | float32 có, gần đầy |
| 15 triệu | 11,5 GB | 46 GB | gần như đầy, không còn chỗ cho LLM/cột lọc | không |
| 50 triệu | 38 GB | 154 GB | không | không |

Vượt ~10 triệu thì phải phân tầng theo **namespace** (agent, dự án, người dùng): chỉ namespace đang dùng nằm trên card, phần còn lại ở SSD và được nạp khi có câu hỏi.

## 4. Thiết kế đề xuất (suy luận, chưa cài đặt hết)

1. **Đường ghi:** ghi bền vào SQLite (SSD) trước, rồi thêm vào đuôi trên card và bản float32 vào RAM (đã đo: lô 64 ~7,5–8 nghìn hàng/s, giới hạn là SQLite).
2. **Đường tìm:** quét 8 bit trên card → lấy 50 ứng viên → xếp lại bằng float32 từ RAM. Không đụng SSD.
3. **Ảnh chụp:** định kỳ ghi cột 8 bit + cột bảng + đánh dấu xoá ra SSD (kèm số phiên bản), để khởi động đọc thẳng lên card. Sau khi sập, nạp ảnh chụp rồi phát lại phần ghi mới hơn từ SQLite (chưa thử sập giữa chừng).
4. **Namespace nguội:** đếm lần dùng gần đây; ít dùng thì đẩy khỏi card (giữ ảnh chụp trên SSD), có câu hỏi thì nạp lại. Mỗi nạp ~ vài trăm ms mỗi triệu vector, nên lần hỏi đầu vào namespace nguội chậm hơn rõ; cần cho agent biết ("đang nạp") hoặc nạp trước khi biết sắp dùng.
5. **Nội dung văn bản:** chỉ lưu id trong chỉ mục; nội dung lấy từ SQLite/SSD sau khi đã chọn 10 kết quả (10 lần đọc, không phải 50), có cache RAM cho nội dung hay dùng.
6. **Gợi ý cần kiểm (chưa đo):** nếu xếp lại bằng chính điểm 8 bit trên card với nhiều ứng viên hơn mà recall vẫn đủ, có thể bỏ hẳn bản float32 trong RAM và tiết kiệm 4 lần bộ nhớ ấm; cần đo recall@10 so với bản xếp lại bằng float32 trên dữ liệu thật của bạn.

## 5. Điều nên làm tiếp theo thứ tự giá trị

1. Cài ảnh chụp cột 8 bit và đo khởi động nguội đầy đủ (đọc SSD + tải lên card + bắt đầu trả lời).
2. Đo nạp/đẩy namespace theo yêu cầu trong lúc các agent khác vẫn đang hỏi.
3. Đo sập giữa chừng và khôi phục từ ảnh chụp + phát lại.
4. Đo xếp lại bằng 8 bit (mục 4.6) để biết có bỏ được bản float32 không.

## 6. Giới hạn của bản ghi này

Chỉ một ổ NVMe (SN570, loại không có bộ nhớ đệm DRAM riêng, hạng phổ thông), một lượt đo, ổ dùng chung; ổ khác (đặc biệt NVMe cao cấp hoặc nhiều ổ) cho độ trễ ngẫu nhiên thấp hơn và có thể thay đổi con số 7 ms. Mẫu đọc: đúng các hàng 3 KB, không phải trang 4 KB trong đĩa chia sẻ với hệ điều hành. Chưa đo tải lên card, chưa đo trên Linux, chưa so với Redis hay Milvus.

## 7. Ảnh chụp và khởi động nguội (đã đo, 2026-12-13)

Chương trình [snapshot_cold.py](snapshot_cold.py), số liệu [results_cold_start.json](results_cold_start.json). Mỗi cách bật lại chạy trong **một tiến trình mới** (tính cả nạp thư viện, khởi tạo card, biên dịch nhân), 3 lần mỗi cách, cùng máy và ổ như mục 2. 1 triệu vector, 9.972 hàng đã xoá (1%, hạt giống 2026) được lưu cùng ảnh chụp. Cách chạy: `cd H:\SynVec; python snapshot_cold.py --reps 3` (khoảng 2 phút).

Ảnh chụp là một tệp 769 MB: tiêu đề 4 KB (nhận dạng, phiên bản, số hàng, thang, số thứ tự, CRC32 dữ liệu và CRC32 tiêu đề), cột 8 bit đúng như đang nằm trên card, rồi bảng đánh dấu hàng sống. Ghi vào tệp tạm, `fsync`, rồi đổi tên, nên hoặc có ảnh chụp đầy đủ hoặc không có gì. Ghi mất **1,36 s**.

| Cách bật lại | Từ lệnh chạy đến trả lời câu đầu tiên | Chi tiết (giây) |
|---|---|---|
| Dựng lại từ vector float32 | **7,9–8,3 s** (cả tiến trình 8,5–9,2) | đọc 3 GB: 1,34 · tính thang: 0,5 · nén + tải lên card: 5,6–5,9 |
| Ảnh chụp, đọc không đệm (như vừa bật máy) | **1,04–1,15 s** (cả tiến trình 2,8–3,4) | nạp thư viện: 0,3 · khởi tạo card: 0,07–0,09 · đọc 769 MB: 0,39–0,41 · kiểm CRC: 0,06–0,07 · tải lên card: 0,17 |
| Ảnh chụp, đọc qua bộ nhớ đệm (tiến trình sập nhưng máy còn chạy) | **0,89–1,06 s** (cả tiến trình 2,7–3,0) | đọc: 0,32–0,35 |

Nghĩa là trả lời được câu đầu tiên nhanh gấp **~7–8 lần** so với dựng lại, và chi phí kiểm CRC chỉ 0,06 s nên không có lý do tắt kiểm tra.

**Ấm dần.** Lúc vừa nạp xong cột 8 bit thì bản float32 chưa có trong RAM. Hệ thống trả lời ngay, xếp lại 50 ứng viên bằng cách đọc thẳng từ SSD, trong lúc một luồng nền nạp 3 GB float32 vào RAM:

- RAM đầy đủ sau **2,2–2,8 s** kể từ lúc chạy (khoảng 1,3–1,6 s sau câu trả lời đầu tiên).
- Trong thời gian đó trả lời được 32–45 câu, mỗi câu **p50 ~33 ms** (không phải 7 ms ở mục 2, vì luồng nạp nền đang chiếm ổ đọc cùng lúc); một lượt có đuôi tới 127–160 ms.
- Sau đó mỗi câu p50 **2,0–2,5 ms**, như lúc chạy bình thường.

**Độ đúng.** Kết quả của mọi câu (32 câu × mọi lượt, cả giai đoạn xếp lại từ SSD và từ RAM) **giống hệt NumPy độc lập** trên tập hàng sống (đã trừ 1% hàng xoá). Cả ba cách đều khớp.

**Tệp hỏng bị từ chối, không nạp lặng lẽ** (bốn trường hợp, tiến trình mới mỗi lần): lật 1 byte giữa cột → sai CRC dữ liệu; lật 1 byte tiêu đề → sai CRC tiêu đề; lật 1 byte bảng đánh dấu sống → sai CRC dữ liệu; cắt cụt 1 MiB → báo tệp bị cắt cụt.

Giới hạn: ổ NVMe phổ thông, một máy, card dùng chung nên số tuyệt đối nhiễu (lần 2 của cách ảnh chụp có đuôi dài). "Không đệm" là đọc xuống đĩa thật, nhưng ổ vẫn có thể có bộ nhớ đệm trong. Sau khi dựng lại, các câu đầu có đuôi 24–31 ms (p95) chưa rõ nguyên nhân (có thể do bộ nhớ vừa cấp phát hoặc card dùng chung). Chưa gắn số thứ tự ảnh chụp với nhật ký SQLite để phát lại phần ghi sau ảnh chụp, nên chưa phải khôi phục sau sập hoàn chỉnh; chưa đo tải lại khi nhiều namespace; ghi ảnh chụp đang lúc có ghi/tìm đồng thời chưa thử (bản này chụp lúc yên tĩnh); chỉ Windows.
