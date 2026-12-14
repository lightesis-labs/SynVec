# Ghi và tìm vector cùng lúc trên SynBit

## Khi nào truy vấn thấy bản ghi mới?

```mermaid
flowchart TD
    A["Lô vector mới"] --> B["Ghi xong vào SQLite"]
    B --> C["Nén và ghi thêm vào cuối vùng trên card"]
    C --> D["Công bố số hàng mới"]
    D --> E["Câu hỏi tiếp theo chốt số hàng"]
    E --> F["Quét đến giới hạn đã chốt"]
    F --> G["Chấm lại 50 ứng viên và trả 10 kết quả"]
```

Một luồng ghi và một luồng tìm dùng hai hàng đợi CUDA. Khoá chung chỉ bảo vệ số hàng đã công bố. Luồng ghi chờ card xác nhận trước khi tăng số hàng này. Một câu hỏi đã bắt đầu vẫn dùng giới hạn cũ dù lô mới hoàn thành giữa chừng. Nếu cần đọc ngay sau khi ghi, ứng dụng nên đợi mốc công bố. Chỉ biết SQLite đã lưu xong thì vẫn có thể thấy phiên bản cũ.

Bố trí theo cột với khoảng cách cố định giữa hai cột. Mỗi lần chỉ chuyển phần mới lên card, không dựng lại chỉ mục. Cách này cần chừa chỗ trước và giữ nguyên thang nén. Thử nghiệm chỉ **thêm** dữ liệu. Sửa, xoá hoặc thay đổi thang nén cần cách quản lý phiên bản khác.

## Cách chạy lại

Từ thư mục dự án, dùng bộ [Cohere đã chuyển đổi](../quant_1m/README.md) gồm `base.npy`, `queries.npy`, `published_neighbors.npy` và môi trường có SynBit Rust cùng CUDA.

```powershell
$env:OPENBLAS_NUM_THREADS="4"
.venv\Scripts\python concurrent_vectors.py
```

[Chương trình](concurrent_vectors.py) in JSON ra đầu ra chuẩn, tiến độ ra luồng báo lỗi. Dùng `--quick` để thử nhỏ, bỏ bước so với đáp án công bố. Dùng `--data` để chọn thư mục dữ liệu cùng định dạng và `--gpu` để chọn card. Từng phép đo tạo kho SQLite tạm riêng trên ổ chứa thư mục thí nghiệm.

- Máy dùng chung, Intel Core i5-13600K, SSD NVMe WD Blue SN570 1 TB, RTX 4070 12 GB, trình điều khiển 610.88, Windows 11 bản 26300, Python 3.14.5, NumPy 2.5.5, SQLite 3.50.4.
- Một triệu vector thật, mỗi vector gồm 768 số float32. Nén 8 bit theo **một thang chung**, học từ mỗi hàng thứ 9 của 934.464 hàng đầu, bắt đầu từ hàng 0. Lấy phân vị 99,9% của trị tuyệt đối. Cách này dùng lại phép chấm điểm của [thí nghiệm nén](../quant_1m/speed.py). Mã nén chiếm 768 MB trên card, chưa tính bộ nhớ tạm. Chấm lại bằng dữ liệu gốc ánh xạ từ tệp.
- Không lấy mẫu ngẫu nhiên. Dùng 32 câu đầu của bộ Cohere và bốn câu hỏi bằng chính các vector ở đầu và giữa hai đoạn ghi thêm. Lặp theo thứ tự cố định. Mỗi lần chỉ xử lý một câu hỏi. Lô ghi đã có sẵn, chưa tính chờ gom lô hay thời gian tạo vector.
- Ghi từng hàng bắt đầu với 997.952 hàng rồi thêm 2.048. Hai cỡ lô còn lại bắt đầu với 934.464 hàng rồi thêm 65.536. Trước mỗi lần thử, xoá phần mã nén sắp ghi trên card và làm nóng bằng tám câu hỏi. Phần cũ nằm sẵn trên card và trong tệp gốc. SQLite chỉ chứa phần thêm, mỗi hàng gồm mã số và vector gốc. Mỗi lô là một giao dịch, bật WAL và `synchronous=FULL`.
- Đo bằng đồng hồ máy từ lúc bắt đầu chèn lô đến lúc công bố, gồm cả lưu SQLite, nén và cập nhật card. Đo tìm từ trước khi chốt số hàng đến khi có 10 kết quả. Chạy thêm lần chỉ ghi và phát lại từng câu hỏi ở đúng số hàng cũ khi đã ngừng ghi. Đổi thứ tự cỡ lô mỗi vòng, đảo thứ tự chỉ ghi và ghi kèm tìm ở vòng hai. Phép phát lại luôn chạy sau nên có thể hưởng lợi từ bộ nhớ đệm.
- Sau khi đo, đối chiếu từng danh sách 10 mã theo thứ tự với lần phát lại và với [NumPy độc lập](../quant_1m/recall.py) dùng cùng quy tắc nén và chấm lại. Tách riêng việc đánh giá độ gần đúng bằng cách lọc đáp án Cohere theo số hàng đã công bố, lấy 10 mã đầu rồi tính tỷ lệ tìm lại được. Chỉ dùng 32 câu hỏi gốc cho tỷ lệ này. Kiểm tra thêm từng byte khi mở lại SQLite, mã nén của toàn bộ phần thêm trên card và tìm lại hàng đầu, giữa, cuối sau khi ghi.

## Kết quả

Ba vòng đầy đủ (chạy 2026-12-13, 4 phút 49 giây, thoát mã 0, mọi bước kiểm tra đều đạt). Số liệu gốc: [results_concurrent.json](results_concurrent.json). Mỗi ô dưới đây là **ba vòng** viết cách nhau bằng dấu gạch chéo; p50 là giá trị giữa, p99 là 1% chậm nhất, ms là mili giây.

| Cỡ lô | Chỉ ghi (hàng/giây) | Ghi + tìm (hàng/giây) | Ghi tới lúc thấy được, p50 / p99 (ms) khi ghi + tìm | Tìm, p50 / p99 (ms) | Tìm khi không ghi, p50 (ms) |
|---|---|---|---|---|---|
| 1 hàng | 1036 / 945 / 983 | 408 / 445 / 432 | 1,3–1,5 / 12–13 | 5,0–5,2 / 12,6–15,0 | 4,3–4,9 |
| 64 hàng | 8886 / 9631 / 9832 | 7549 / 8145 / 7578 | 4,7–5,3 / 45–60 | 4,8–5,4 / 11–14 | 4,2–4,9 |
| 512 hàng | 11657 / 8245 / 9845 | 10960 / 12261 / 9564 | 39–49 / 84–139 | 4,2–5,5 / 10,6–18,6 | 4,5–4,8 |

Điều rút ra:

- **Nhất quán**: mọi câu hỏi (cả 3 cỡ lô, 3 vòng) trả đúng danh sách 10 mã theo thứ tự như NumPy độc lập ở **đúng số hàng đã công bố của lúc đó**; không có lần nào thấy lô dở dang. Phát lại ở cùng số hàng khi đã ngừng ghi cho kết quả y hệt. Tìm chính vector vừa ghi luôn thấy nó (kể cả khi đang có lô công bố giữa chừng: 730–815 lượt tìm bị chen ngang ở lô 1 và 64, 128 ở lô 512). Mã nén toàn bộ phần thêm trên card khớp từng byte, SQLite mở lại khớp từng byte.
- **Độ gần đúng**: recall@10 so với đáp án Cohere đã công bố là 0,984 (lô 1) và 0,986–0,987 (lô 64, 512). Gần với phép đo không ghi (0,989 ở [thí nghiệm nén](../quant_1m/README.md)), nên ghi đồng thời không làm kết quả kém đi.
- **Ghi làm chậm tìm rất ít**: p50 của tìm khi đang ghi 4,2–5,5 ms so với 4,3–4,9 ms khi chỉ phát lại. Phần đuôi chậm hơn một chút (p99 10–15 ms, một vòng ở lô 512 có lượt tệ nhất 79 ms).
- **Tìm làm chậm ghi, nhiều nhất ở lô nhỏ**: lô 1 hàng giảm từ ~1000 xuống ~430 hàng/giây (gấp 2,3 lần), vì mỗi lượt công bố tranh nhau với truy vấn quét 768 MB trên card. Lô 64 giảm ~15–20%, lô 512 gần như không giảm (dao động giữa các vòng lớn hơn mức chênh).
- **Nút thắt ghi là SQLite với `synchronous=FULL`**, không phải card: bước đưa lô lên card chỉ ~0,3–0,8 ms (lô 1, 64) và 5–7 ms (lô 512) ở p50, còn lưu SQLite chiếm phần lớn thời gian. Lô 64 đem lại ~9–10 nghìn hàng/giây với độ trễ thấy được ~3–5 ms ở p50.
- **Dao động**: máy dùng chung và Windows có thể hạ ưu tiên tiến trình, nên các vòng khác nhau tới 40% ở lô 512 và đuôi (p99, lớn nhất) thất thường. Đừng đọc chênh lệch dưới ~20% là thật. Một lượt chạy khác trước đó (không lưu) cũng có vài lượt tìm chậm bất thường kể cả khi đã ngừng ghi.

Giới hạn: chỉ có **một** luồng ghi và **một** luồng tìm, mỗi lượt một câu hỏi; chỉ thêm bản ghi (không sửa/xoá/đổi thang nén); 1 triệu hàng, chưa phải 64 triệu; chưa đo mất điện giữa chừng hoặc nhiều agent cùng hỏi.

## Nhiều agent cùng hỏi (ghi liên tục lô 64)

Chương trình [concurrent_agents.py](concurrent_agents.py), số liệu gốc [results_agents.json](results_agents.json) (2026-12-13, 7 phút 43 giây, thoát mã 0). Cùng 1 triệu vector, cùng máy và cách nén như trên. Mỗi "agent" là một luồng Python hỏi liên tục (hỏi xong là hỏi tiếp, không nghỉ), 1, 4, 8, 16 agent. So hai cách phục vụ trên cùng chỉ mục:

- **Xếp hàng (serial)**: mỗi agent tự quét một câu hỏi, các agent chờ nhau qua một khoá.
- **Gom chung (batched)**: một luồng gom mọi câu đang chờ (tối đa 8) rồi quét một lượt. Không chờ thêm để gom; nếu chỉ có ít câu thì đệm bằng bản sao câu đầu.

Mỗi cấu hình chạy hai vòng đổi thứ tự. "Có ghi" là ghi lô 64 suốt 65.536 hàng như trên. "Không ghi" chạy 5 giây trên chỉ mục đầy đủ. Độ trễ tính từ lúc agent gửi câu đến lúc có 10 mã (kể cả chờ). Trong bảng, hai số là hai vòng.

| Agent | Cách | Câu/giây (không ghi) | Câu/giây (có ghi) | Độ trễ p50 ms (không ghi → có ghi) |
|---|---|---|---|---|
| 1 | xếp hàng | 196 / 232 | 197 / 226 | 3,9–4,6 → 4,2–4,4 |
| 1 | gom chung | 76 / 86 | 89 / 90 | 10,6–11,2 → 10,1–10,3 |
| 4 | xếp hàng | 202 / 215 | 206 / 226 | 17,4–18,2 → 16,7–18,1 |
| 4 | gom chung | 182 / 170 | 198 / 185 | 20,1–20,5 → 19,5–21,0 |
| 8 | xếp hàng | 282 / 257 | 232 / 225 | 28–30 → 31–34 |
| 8 | gom chung | 387 / 351 | 368 / 311 | 19,9–21,7 → 20,7–22,1 |
| 16 | xếp hàng | 291 / 272 | 243 / 222 | 53–57 → 64–66 |
| 16 | gom chung | 721 / 691 | 709 / 703 | 21,1–22,0 → 21,5–21,6 |

Điều rút ra:

- **Nhất quán giữ nguyên**: 32 lượt chạy, hơn 50.000 câu trả lời, mỗi câu được so từng mã, theo thứ tự, với NumPy độc lập ở đúng số hàng đã công bố lúc quét; không lần nào lệch hay thấy lô dở dang. Có 500–4.900 lượt hỏi bị lần công bố chen ngang mỗi lượt chạy. SQLite mở lại và mã nén trên card khớp từng byte. recall@10 = 0,986–0,987 khi đang ghi và 0,984 khi chỉ đọc đầy đủ (hai mốc có số hàng khác nhau, không so trực tiếp).
- **Ít agent (1–4): xếp hàng tốt hơn hoặc bằng**. Gom chung với 1 agent chậm hơn ~2,4 lần (10 ms so 4,4 ms) vì luôn quét đủ 8 câu dù chỉ có 1 câu thật, cộng thêm bước chuyển luồng. Với 4 agent hai cách gần ngang (~200 câu/giây).
- **Nhiều agent (8–16): gom chung thắng rõ**. Với 16 agent: ~700 câu/giây so ~220–290, độ trễ p50 ~21 ms so 53–66 ms (gấp 2,5–3 lần cả hai chiều). Xếp hàng chỉ đạt trần ~230–290 câu/giây, độ trễ tăng gần tuyến tính theo số agent. Gom chung mất ~10–11 ms cho một lượt 8 câu, gần như không đổi theo số agent từ 8 trở lên.
- **Ghi làm chậm tìm ít**: ở 16 agent gom chung 709/703 so 721/691 câu/giây khi không ghi. Cách xếp hàng giảm nhiều hơn (291/272 → 243/222), vì ghi và xếp hàng tranh nhau cùng một đường quét.
- **Tìm chung làm chậm ghi một chút**: ghi lô 64 đạt ~8,3–10,6 nghìn hàng/giây khi xếp hàng nhưng ~6,7–8,2 nghìn khi gom chung (so ~8,9–9,8 nghìn khi chỉ ghi ở thí nghiệm trước). Độ trễ từ lúc ghi đến lúc thấy được: p50 3,2–4,7 ms (xếp hàng) so 5,3–6,1 ms (gom chung); p99 43–67 ms cả hai.
- **Đuôi chậm hiếm nhưng có thật**: một lượt gom chung 8 agent có câu chậm 812 ms và một lô ghi chậm 733 ms trong cùng lúc; một lượt xếp hàng 16 agent có câu chậm 305 ms. Chưa tìm ra nguyên nhân (nghi máy dùng chung hoặc Windows hạ ưu tiên), nên đừng coi p100 là ổn định.

Giới hạn: tất cả agent là luồng Python trong **một** tiến trình nên chung một khoá GIL; phần tách kết quả (chọn 50 ứng viên, chấm lại 10) chạy trên CPU trong cùng tiến trình và nằm trong con số trên. Gom chung dùng nhân cố định 8 câu và đệm (chưa có nhân 2, 4 câu), nên với ít agent bị thiệt. Agent hỏi không nghỉ (tải tối đa), chưa có tải thật theo kiểu rải rác. Vẫn chỉ thêm bản ghi, 1 triệu hàng, một luồng ghi, một card.

## Sửa và xoá bản ghi khi đang tìm

Chương trình [concurrent_updates.py](concurrent_updates.py), số liệu gốc [results_updates.json](results_updates.json) (2026-12-13, 6 phút, thoát mã 0). Cùng 1 triệu vector, nén 8 bit, chỉ mục trên card.

**Hai cách "sửa" và kết quả:**

```mermaid
flowchart TD
    A["Cần sửa/xoá một bản ghi"] --> B{"Cách làm"}
    B --> C["Ghi đè tại chỗ trên card"]
    B --> D["Thêm bản mới ở cuối + đánh dấu bản cũ"]
    C --> E["Quét đang chạy có thể đọc vector nửa cũ nửa mới"]
    D --> F["Mỗi câu hỏi chốt số hàng và phiên bản đánh dấu lúc bắt đầu"]
    F --> G["Lấy 64 ứng viên, bỏ hàng đã đánh dấu, chấm lại 10"]
```

- **Ghi đè tại chỗ là không an toàn.** Thử ghi đè luân phiên 64 hàng (hai bộ vector X, Y) trong lúc quét liên tục, 5 giây, hai vòng: 85% và 91% số lượt quét (978/1149 và 1264/1391) có ít nhất một hàng có điểm không phải của bản cũ cũng không phải của bản mới; tổng 62.577 và 80.883 hàng như vậy. Nghĩa là câu hỏi có thể thấy một vector "lai". Thử này cố ý ghi đè rất dồn dập (3.500–3.900 lần ghi đè trong 5 giây), tần suất thật sẽ thấp hơn, nhưng lỗi có thật. Không dùng cách này.
- **Cách dùng được: thêm bản mới + đánh dấu bản cũ đã bỏ.** Mỗi lô 64 thao tác: 32 thêm mới, 16 sửa (vector mới thêm vào cuối, bản cũ bị đánh dấu), 16 xoá (đánh dấu). Một lô là một giao dịch SQLite (`vectors` + nhật ký thao tác `ops`), sau đó nén và nối lên card, ghi số phiên bản đánh dấu rồi mới công bố (số hàng, phiên bản) mới. Câu hỏi nào đang quét vẫn dùng phiên bản đã chốt lúc bắt đầu. Để chọn nạn nhân, một nửa lấy từ các hàng đứng đầu bảng xếp hạng của chính các câu hỏi (để bộ lọc thật sự có việc), nửa còn lại lấy ngẫu nhiên.
- **Đúng**: mọi câu trả lời (khoảng 14.600 câu, 12 lượt chạy × 2 vòng) được so từng mã, theo thứ tự, với NumPy độc lập ở đúng (số hàng, phiên bản) đã chốt; không lần nào trả hàng đã bị bỏ. Số ứng viên bị bỏ ở mỗi câu khớp với tính độc lập. Sau khi xong: bản ghi SQLite, nhật ký thao tác (dựng lại bảng đánh dấu từng phiên bản) và mã nén trên card đều khớp từng byte. Mỗi lượt chạy có 32.768 hàng bị đánh dấu (16.384 sửa + 16.384 xoá) và 49.152 hàng thêm vào cuối; 750–830 phiên bản được công bố, 770–1.280 lượt hỏi bị chen ngang bởi lần công bố.

| Agent | Câu/giây (không thao tác → có thao tác) | Độ trễ p50 ms (không → có) | Thao tác ghi/giây (có thao tác) | Ghi tới lúc thấy được p50 / p99 ms |
|---|---|---|---|---|
| 1 | 208 / 201 → 147 / 173 | 4,3–4,5 → 5,0–5,4 | 7.855 / 8.853 | 4,5–5,6 / 50–54 |
| 4 | 245 / 227 → 181 / 210 | 15,6–16,3 → 18,0–21,2 | 9.047 / 10.562 | 3,9–5,1 / 47–48 |
| 8 | 250 / 211 → 193 / 193 | 30,7–32,6 → 39,3–39,7 | 9.307 / 9.419 | 4,4–4,6 / 52–54 |

(Hai số là hai vòng.) Xếp hàng từng câu như thí nghiệm trước.

- **Chi phí**: có thao tác liên tục thì độ trễ p50 của tìm tăng ~10–36% (+0,7–5,6 ms) và số câu/giây giảm ~10–30%, nhiều hơn một chút so với ghi chỉ thêm; thao tác (64 mỗi lô) đạt ~8–10 nghìn/giây. Nút thắt vẫn là SQLite `FULL`.
- **Cái giá của đánh dấu**: ở thử nghiệm này mỗi câu hỏi bị bỏ trung bình ~28–31 trong 64 ứng viên (vì nạn nhân cố ý lấy từ hàng đầu bảng), nên vẫn còn ≥ 10 ứng viên sống ở mọi câu (`short_results` = 0). Nếu tỷ lệ hàng bị xoá gần kết quả cao hơn nữa, 64 ứng viên sẽ không đủ; cần lấy nhiều ứng viên hơn theo tỷ lệ đánh dấu, hoặc dọn (đóng gói lại) chỉ mục định kỳ. Thí nghiệm chưa đo việc dọn.
- **Không gian**: các hàng đã đánh dấu vẫn chiếm chỗ trên card và vẫn tốn thời gian quét (quét cả hàng chết); chưa có cơ chế thu hồi chỗ.

Giới hạn: một luồng ghi; agent là luồng Python (xếp hàng); chỉ một vòng chọn nạn nhân theo hạt giống cố định (0 và 1); 1 triệu hàng, một card; chưa đo mất điện giữa chừng hay dựng lại chỉ mục từ SQLite.

## Dọn chỉ mục sau nhiều lần xoá

Chương trình [compaction.py](compaction.py), số liệu gốc [results_compaction.json](results_compaction.json) (2026-12-13, 3 phút 31 giây, thoát mã 0). 1 triệu vector, nén 8 bit, 32 câu hỏi × 3 lần mỗi kiểu xoá (96 lượt tìm). Cách "dọn" ở đây: gom các hàng còn sống sang một vùng mới liền nhau trên card bằng một nhân gom (không qua máy), rồi đổi sang vùng mới; vùng cũ giải phóng sau. Các hàng giữ nguyên thứ tự nên kết quả không đổi.

Cách tìm trên chỉ mục **chưa dọn** (để vẫn đúng khi nhiều hàng đã bị xoá): lấy 64 ứng viên; nếu chưa đủ 50 hàng sống thì lấy nhiều hơn (gấp 4 nếu chưa thấy hàng sống nào, còn lại theo tỷ lệ sống vừa thấy, tối thiểu gấp đôi) rồi lấy lại; cắt đúng 50 hàng sống đầu, chấm lại 10. Kết quả **phải giống hệt** chỉ mục chỉ chứa hàng sống (NumPy độc lập); cả 7 kiểu, cả trước và sau khi dọn, đều đúng từng mã ở mọi câu.

| Kiểu xoá | Hàng chết | 64 ứng viên cố định thiếu 50 sống / thiếu 10 sống (trên 32 câu) | Số ứng viên cần (trung bình) | Tìm p50 chưa dọn → đã dọn (ms) | Dọn trên card (ms) | Vùng card sau dọn |
|---|---|---|---|---|---|---|
| ngẫu nhiên 10% | 100.000 | 0 / 0 | 64 | 8,4 → 4,0 | 42 | 659 MiB |
| ngẫu nhiên 25% | 250.000 | 22 / 0 | 108 | 4,6 → 3,8 | 33 | 549 MiB |
| ngẫu nhiên 50% | 500.000 | 32 / 0 | 137 | 8,3 → 4,1 | 28 | 366 MiB |
| ngẫu nhiên 75% | 750.000 | 32 / 1 | 279 | 5,8 → 2,4 | 14 | 183 MiB |
| xoá 30 láng giềng/câu | 960 (0,1%) | 32 / 0 | 128 | 8,3 → 3,7 | 47 | 732 MiB |
| xoá 100 láng giềng/câu | 3.183 (0,3%) | 32 / 32 | 256 | 5,4 → 3,4 | 34 | 730 MiB |
| xoá 300 láng giềng/câu | 9.435 (0,9%) | 32 / 32 | 1.024 (3 lần lấy) | 9,4 → 3,3 | 49 | 726 MiB |

Điều rút ra:

- **Số ứng viên cố định không đủ, dù tỷ lệ chết rất nhỏ.** Chỉ cần xoá 0,3% hàng nếu chúng là láng giềng của câu hỏi, 64 ứng viên không còn hàng sống nào (32/32 câu thiếu cả 10 lẫn 50). Tỷ lệ chết trung bình không nói lên điều đó; quan trọng là hàng chết nằm ở đâu so với câu hỏi. Vì vậy phải có vòng "lấy thêm cho tới khi đủ 50 sống" (kết quả luôn đúng, chỉ chậm thêm 1–2 lần lấy).
- **Chưa dọn chậm hơn đã dọn khoảng 1,2–2,5 lần ở p50 (có nhiễu lớn)** vì phải quét cả hàng chết và lấy nhiều ứng viên hơn: ví dụ xoá 75% thì còn quét 4 lần số hàng cần thiết. Máy dùng chung nên cùng một cấu hình lệch tới 2 lần giữa hai lượt chạy (xem dưới); đừng đọc từng ô riêng lẻ, chỉ đọc xu hướng.
- **Dọn trên card rất nhanh: 14–49 ms** cho 1 triệu hàng (gồm lập danh sách hàng sống, cấp vùng mới, nạp danh sách lên card và nhân gom), tức khoảng 360–610 lần nhanh hơn dựng lại cột từ vector gốc (5–21 giây, đọc tệp gốc, nén lại, nạp lên; đây chỉ là đọc tệp, chưa gồm đọc từ SQLite). Cần thêm một vùng card tạm bằng kích thước vùng mới trong lúc gom (tối đa ~730 MiB ở đây).
- **Dọn trong lúc 4 agent đang tìm** (xoá ngẫu nhiên 50% và xoá 300 láng giềng/câu): mọi câu trả lời (2.223 câu) đều đúng như chỉ mục chỉ có hàng sống, kể cả những câu đang chạy lúc đổi vùng. Nhân gom chạy 23–34 ms chồng với các lượt quét, chỉ 6 lượt hỏi trùng khoảng đó (độ trễ p50 38–48 ms so 25–29 ms trước đó). Bước đổi vùng phải chờ các lượt đang quét xong (khoảng 23 ms ở đây). Sau khi đổi, độ trễ p50 giảm (25 → 16 ms và 29 → 20 ms).
- **Kết quả âm / bài học**: lần đầu mình đoán số ứng viên theo tỷ lệ sống thì khi chưa thấy hàng sống nào nó vọt lên 4.000 (đáng lẽ vài trăm), làm tìm chậm gấp 2–3 lần (p50 14,3 và 10,7 ms ở hai kiểu xoá láng giềng); đổi thành gấp 4 thì hết (5,4 và 9,4 ms). Mỗi kiểu chỉ chạy một lượt nên số này chỉ là dấu hiệu. Số liệu lần đó giữ ở [results_compaction_first_estimator.json](results_compaction_first_estimator.json).

Giới hạn: lúc dọn **không** có thao tác xoá hay thêm mới chạy cùng (tức là chưa xử lý các thao tác đến giữa lúc đang gom); số hàng sống ≥ 50; một card; tất cả agent là luồng Python trong một tiến trình; chưa định ngưỡng nên dọn khi nào (gợi ý từ số liệu: dọn khi tỷ lệ chết vượt ~25% hoặc khi vòng lấy thêm ứng viên xảy ra thường xuyên); chưa dựng lại từ SQLite; một vòng đo (nhiễu máy dùng chung).

## Ít agent vẫn nhanh: chọn nhân quét vừa cỡ ("flex")

Mục "Nhiều agent cùng hỏi" cho thấy cách gom cố định 8 câu/lượt làm 1 agent chậm hơn 2 lần (phải đệm thêm 7 câu giả). Ở đây thêm cách thứ ba, **flex**: luồng gom đếm số câu đang chờ rồi dùng nhân quét hẹp nhất đủ chứa (1, 2, 4 hoặc 8 câu). Chạy: `python concurrent_agents.py --flex` (mã [concurrent_agents.py](concurrent_agents.py), số liệu [results_agents_flex.json](results_agents_flex.json), 2026-12-13). 1 triệu vector, 1/2/3/4/6/8 agent, có và không có SQLite ghi lô 64, 2 vòng, 72 lượt chạy, 67.186 câu trả lời, **mọi câu đều đúng như NumPy** ở đúng số hàng đã công bố, và cột trên card cuối mỗi lượt khớp từng mã.

Bảng: câu/giây (q/s) và độ trễ p50 (ms), trung bình hai vòng, **không ghi**. Cột "ghi" là hàng/giây SQLite khi có ghi cùng lúc.

| Agent | Xếp hàng (serial) | Gom cố định 8 | **Flex** | Ghi: serial / gom 8 / flex |
|---|---|---|---|---|
| 1 | 240 q/s · 5,9 | 105 · 12,9 | **244 · 5,9** | 13,8k / 10,0k / 13,8k |
| 2 | 249 · 11,8 (*) | 51 · 39,3 | 106 · 18,6 (*) | 10,3k / 6,4k / 10,0k |
| 3 | 107 · 28,0 | 75 · 39,3 | **195 · 15,6** | 10,2k / 7,5k / 9,9k |
| 4 | 136 · 30,7 | 102 · 39,2 | **186 · 21,4** | 10,1k / 6,5k / 9,8k |
| 6 | 108 · 55,6 | 150 · 39,7 | **205 · 29,3** | 9,1k / 6,5k / 8,0k |
| 8 | 108 · 74,5 | 203 · 39,1 | **270 · 29,6** | 10,2k / 6,5k / 7,9k |

Điều rút ra:

- **Flex sửa đúng chỗ yếu:** 1 agent nhanh bằng xếp hàng (5,9 ms, trước đây gom 8 mất 12,9 ms). Từ 3 agent trở lên flex nhanh hơn xếp hàng 1,4–2,5 lần về q/s và độ trễ p50 thấp hơn 1,4–2,5 lần (8 agent: 74,5 → 29,6 ms), và luôn hơn gom cố định 8.
- **Ghi SQLite gần như không bị ảnh hưởng ở ≤4 agent** (flex 9,8–13,8k hàng/s so xếp hàng 10,1–13,8k); ở 6–8 agent ghi chậm hơn một chút (khoảng 8k so ~10k) vì quét nhiều câu một lượt chiếm card lâu hơn. Gom cố định 8 làm ghi chậm hơn rõ (6,4–10k).
- **Ô 2 agent (*) không kết luận được:** xếp hàng vòng 1 chỉ 108 q/s (p50 18,5 ms) nhưng vòng 2 tới 390 q/s (p50 5,0 ms); flex hai vòng đều ~106 q/s (p50 18,6 ms). Độ trễ rơi vào các nấc 5 / 18 / 28 / 39 ms cho thấy card đang bị tiến trình khác dùng chung chia thời gian, nên số tuyệt đối trong lượt đo này thấp hơn lượt trước (xếp hàng 4 agent: 136 q/s so ~200 q/s trước đây) và không so được giữa hai bảng; chỉ so các cột trong cùng bảng. Cần đo lại trên card trống để biết flex có thua xếp hàng ở 2 agent hay không.
- **Với 1–2 agent trực tiếp thì flex = xếp hàng**; lợi thế của gom chỉ xuất hiện khi hàng đợi có ≥2 câu cùng lúc (số câu trung bình mỗi lượt quét: 1,0 ở 1–2 agent, 1,5 ở 3, 2,0 ở 4, 3,0 ở 6, 4,0 ở 8; nghĩa là chỉ khoảng nửa số agent đang chờ cùng lúc).
- Độ trễ đuôi (p99) của flex 22–34 ms ở 3–8 agent, lớn nhất 77 ms (4 agent, có ghi); xếp hàng lớn nhất 90 ms (1 agent, có ghi).

Giới hạn: chỉ có nhân 1, 2, 4, 8 câu (câu thừa được đệm bằng bản sao câu đầu, kết quả bỏ đi); chưa quét 16 agent lần này; card dùng chung nên số tuyệt đối nhiễu; luồng gom chưa chờ thêm vài mili-giây để gom đầy (có thể tăng q/s nhưng tăng độ trễ).

## Lọc theo cột kèm tìm vector (dữ liệu bảng có cấu trúc)

Chương trình [filtered.py](filtered.py), số liệu [results_filtered.json](results_filtered.json) (2026-12-13). 1 triệu vector Cohere, mỗi hàng có thêm 4 cột số nguyên **tổng hợp** (hạt giống 2026, vì bộ Cohere không có cột bảng): `loai` 0–31 (phân bố lệch: loại 0 chiếm 24,7%, loại 31 chỉ 0,8%), `nam` 2000–2025, `chu` 0–999, và `xa` (bằng 0 ở các hàng nằm trong 100 láng giềng gần nhất của một câu hỏi, còn lại bằng 1). Bộ lọc = các khoảng giá trị nối bằng "và". 32 câu hỏi × 3 lần mỗi bộ lọc. Hai cách "pre" và "part" **đúng từng mã so với NumPy** ở mọi câu (8 bộ lọc × 32 câu).

Ba cách tìm 10 hàng gần nhất trong các hàng thoả bộ lọc:

- **post (lọc sau)** — tìm như thường, bỏ hàng không thoả, lấy thêm ứng viên cho đến đủ 50 (đúng cách bài dọn chỉ mục). Không cần thêm gì trên card, nhưng cần danh sách hàng thoả bộ lọc tính trên máy (2–5 ms mỗi bộ lọc, **chưa tính vào cột post**).
- **pre (lọc trước trên card)** — cột bảng nằm trên card; sau khi chấm điểm, một nhân nhỏ đặt điểm thấp nhất cho hàng không thoả, rồi lấy 50 cao nhất. Không phụ thuộc bộ lọc rộng hay hẹp.
- **part (tách phần theo cột `loai`)** — mỗi giá trị `loai` có sẵn một cột vector riêng trên card (xây một lần: 0,12 giây cho cả 32 phần, tốn thêm 768 MB, bằng đúng một bản cột gốc). Bộ lọc có `loai = x` chỉ quét phần x.

Độ trễ p50 (ms); "không lọc" là 2,4 ms:

| Bộ lọc | Hàng thoả | post | pre | part |
|---|---|---|---|---|
| loai = 0 | 24,7% | 4,6 | 3,8 | **1,7** |
| loai = 31 | 0,78% | 10,1 | 3,0 | **0,67** |
| nam từ 2013 | 50% | 3,4 | 3,0 | — |
| nam 2020–2025 và loai 0–3 | 11,8% | 4,0 | 2,9 | — |
| chu = 7 | 0,1% (1.054) | 14,5 (**19/32 câu đúng**) | **3,3** | — |
| loai = 31, nam = 2025, chu < 100 | 36 hàng | 13,4 (**0/32 câu đúng**) | 38,6 | **0,61** |
| xa = 1 (loại các láng giềng gần) | 99,7% | 4,2 | 3,7 | — |
| không hàng nào | 0 | 23,7 | 49,1 | — |

Điều rút ra:

- **Lọc sau (post) không dùng được khi bộ lọc hẹp.** Lấy ứng viên chỉ đến được tối đa 15.625 hàng điểm cao nhất (số nhóm 64 hàng); bộ lọc chỉ còn 0,1% hàng thì nhiều câu không đủ 50 hàng thoả trong số đó, và kết quả **thiếu hoặc sai** (19/32 câu đúng ở `chu = 7`, 0/32 ở bộ lọc 36 hàng). Với bộ lọc rộng (≥ 12%) thì đúng và chỉ chậm hơn không lọc 1,4–1,9 lần.
- **Lọc trước trên card (pre) luôn đúng** và chỉ cách mức không lọc khoảng 0,5–1,3 ms (3,0–3,8 ms so 2,4 ms) khi bộ lọc không quá hẹp; nó không phụ thuộc độ hẹp của bộ lọc hay vị trí các hàng gần câu hỏi (bộ lọc `xa = 1` là trường hợp xấu nhất của post: vẫn 3,7 ms).
- **Tách phần (part) nhanh nhất khi bộ lọc có cột chính:** nhanh hơn pre 2,2 lần (loai 0, 25% hàng) đến 4,5 lần (loai 31, 0,78% hàng) và nhanh hơn cả không lọc (1,4 lần ở loai 0, 3,6 lần ở loai 31) vì chỉ quét phần nhỏ của các hàng; kể cả bộ lọc 36 hàng cũng chỉ 0,6 ms. Đổi lại: tốn thêm một bản cột (768 MB) và phải chọn trước cột chính để tách phần.
- **Điểm yếu còn lại của pre:** khi chỉ còn ít hơn 50 hàng thoả (36 hàng hoặc không hàng nào), mọi hàng không thoả cùng điểm thấp nhất nên đồng hạng ở ngưỡng, bước chọn 50 phải gom gần như toàn bộ hàng (38–49 ms, dù đúng). Cách chữa chưa làm: có chỉ mục theo giá trị cột (danh sách hàng của `chu = 7`), chấm điểm riêng các hàng đó (vài nghìn hàng, chưa tới 1 ms), hoặc đếm số hàng thoả trước để biết nên lấy bao nhiêu.
- **Gợi ý thiết kế (từ số liệu, chưa thử trong hệ thống hoàn chỉnh):** tách phần theo cột hay dùng lọc nhất (ví dụ chủ sở hữu, loại tài liệu), dùng lọc trước trên card cho các cột còn lại, và không dùng lọc sau cho bộ lọc hẹp.

Giới hạn: cột bảng tổng hợp và độc lập với nội dung vector (dữ liệu thật thường tương quan, ví dụ cùng chủ đề thì cùng loại; điều này không làm sai cách đúng-chính-xác ở đây nhưng sẽ đổi tỷ lệ hàng chết ở cách post); chỉ cột số nguyên và khoảng giá trị (chưa có "hoặc", chữ, hay nhiều giá trị rời rạc); chưa có ghi hay sửa cột bảng trong lúc tìm (cột trên card và các phần phải cập nhật cùng hàng vector, chưa đo); một lượt đo, card dùng chung nên số tuyệt đối nhiễu (xa = 1 có một lượt 73 ms ở đuôi p99 của post); một câu hỏi mỗi lần quét.
