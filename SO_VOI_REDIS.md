# Đo đối đầu SynVec và Redis 8 (1 triệu vector thật)

Dữ liệu: Cohere 1 triệu vector × 768 chiều, 32 câu hỏi, top 10, mỗi câu đo 3 lần.
Đáp án chuẩn: tính chính xác bằng float32 trên CPU. "Độ đúng" = trong 10 kết quả, bao nhiêu cái nằm trong đáp án chuẩn.
Máy: RTX 4070 (dùng chung), i5-13600K, Windows 11. Redis 8.12.2 chạy trong Docker (16 luồng tìm kiếm), tắt lưu đĩa.
Mã đo: `redis_bench.py`. Kết quả thô: `results_redis.json`. Chạy: `python redis_bench.py load|flat|synvec|hnsw`.

## 1. Kết quả chính (một client, không lọc)

| Hệ | Độ trễ giữa | Độ đúng | Dựng chỉ mục | Bộ nhớ thêm |
|---|---|---|---|---|
| Redis FLAT (chính xác) | 225 ms | 1.00 | 44 s | 3.7 GB |
| Redis HNSW ef=50 | 2.0 ms | 0.975 | 669 s (~11 phút) | 4.0 GB |
| Redis HNSW ef=200 | 3.9 ms | 0.997 | như trên | như trên |
| SynVec (thẻ đồ họa, 8 bit) | 2.6 ms | 0.984 | vài giây (đọc cột 8 bit) | 0.77 GB trên thẻ |

Nói thẳng: **SynVec nhanh hơn Redis tìm chính xác khoảng 90 lần, nhưng chỉ ngang Redis HNSW** về độ trễ một câu hỏi và độ đúng. Ưu thế thật của SynVec là dựng nhanh (không phải chờ 11 phút), dữ liệu thay đổi không cần dựng lại đồ thị, và lọc theo cột luôn đúng.
Redis cũng ghi nhanh hơn khi không lưu đĩa (33 nghìn hàng/giây so với ~8 nghìn của SynVec có lưu bền bằng SQLite).

## 2. Nhiều client cùng hỏi (không lọc)

- Redis FLAT: 1/2/4/8/16 client = 4 / 7 / 9 / 16 / 31 câu/giây.
- Redis HNSW: 2/4/8/16 client = 940 / 1550 / 1890 / 2175 câu/giây (ô 1 client bị lỗi đo, bỏ qua).
- SynVec (đo trước đó): khoảng 700 câu/giây khi gộp lô, 5.9 ms khi hỏi lẻ.
=> Về thông lượng, **Redis HNSW đang hơn SynVec** (nhiều nhân CPU chạy song song).

## 3. Có lọc theo cột (độ trễ giữa ms / độ đúng)

| Bộ lọc | SynVec (pre) | Redis FLAT | Redis HNSW ef=200 |
|---|---|---|---|
| loai=0 | 2.5 / 0.997 | 195 / 1.00 | 3.2 / 0.997 |
| loai=31 | 2.5 / 0.988 (phân vùng 0.65) | 11 / 1.00 | 8.3 / 1.00 |
| nam≥2013 | 2.4 / 1.00 | 325 / 0.969 (?) | 3.5 / 0.988 |
| nam 2020-25 và loai 0-3 | 2.3 / 0.997 | 132 / 1.00 | 4.7 / **0.938** |
| chu=7 | 2.4 / 0.994 | 2.5 / 1.00 | 2.1 / 1.00 |
| 36 hàng khớp | **38** / 1.00 (phân vùng 0.67) | 3.1 / 1.00 | 2.8 / 1.00 |
| xa=1 (loại hàng xóm gần) | 2.4 / **0.647** | 501 / **0.0** (?) | 4.2 / 0.975 |
| không hàng nào | **33** / 1.00 | 0.7 / 1.00 | 0.7 / 1.00 |

## 4. Chỗ SynVec yếu (đo được)

1. Bộ lọc rất hẹp (ít hơn 50 hàng) hoặc rỗng: 33–38 ms, chậm hơn Redis cả chục lần. Cách chữa: dùng phân vùng (0.7 ms).
2. Bộ lọc loại các hàng xóm gần nhất (xa=1): độ đúng chỉ 0.65 vì bước chọn 50 ứng viên bằng 8 bit không đủ. Redis HNSW chỉnh ef để đạt 0.975.
3. **Thẻ đồ họa "ngủ"**: nếu im hơn ~0.2 giây, câu hỏi kế tiếp mất ~72 ms thay vì 2.5 ms (chậm 30 lần). Gửi một câu "giữ nóng" mỗi 0.05 s giảm xuống ~6 ms nhưng đuôi vẫn tới 90–120 ms. Không phải do CPU ngủ (thử quay vòng vẫn 72 ms), nhiều khả năng là trạng thái xung nhịp của thẻ; chưa kiểm chứng hết. Với AI agent hỏi thưa, đây là rủi ro lớn nhất.
4. Bộ nhớ: SynVec cần 0.77 GB trên thẻ cộng float32 3 GB trong RAM để xếp hạng lại; Redis cần ~3.7 GB dữ liệu + 3.7–4 GB chỉ mục.

## 5. Điều chưa giải thích / hạn chế công bằng

- Redis FLAT cho độ đúng 0.969 (nam≥2013) và 0.0 (xa=1) dù là tìm chính xác: chưa điều tra (có thể do cách Redis xử lý truy vấn lai hoặc cách tôi đọc kết quả). Không dùng hai con số này để kết luận về Redis.
- Redis chạy trong Docker qua mạng nội bộ (ping ~0.4 ms), SynVec chạy cùng tiến trình; chưa đo SynVec qua máy chủ mạng.
- Máy dùng chung với container khác và ứng dụng khác nên số FLAT nhiễu; HNSW ổn hơn.
- Redis tắt lưu đĩa; SynVec đo có lưu bền ở phần ghi.
- Chỉ 32 câu hỏi, 3 lần đo; độ đúng 0.984 = 315/320.

## 7. Đã chữa ba điểm yếu (adaptive.py, kết quả results_adaptive.json)

Cách chữa không đổi cách chấm điểm 8 bit và không đổi dữ liệu. Đo lại trên cùng 1 triệu vector, 32 câu, mỗi câu 3 lần; độ đúng so với đáp án float32 chính xác. Card dùng chung với nhiều ứng dụng khác nên số còn nhiễu (đã đánh thức card trước mỗi vòng đo).

| Điểm yếu | Cách chữa | Trước | Sau |
|---|---|---|---|
| Lọc rất hẹp (36 hàng, hoặc rỗng) chậm | Ước lượng số hàng khớp bằng một mẫu nhỏ của cột; nếu rất ít thì lấy đúng các hàng khớp rồi chấm float32 | 35–59 ms (rỗng: 34–72 ms) | 4–8 ms (rỗng: 1.4–3.9 ms), độ đúng 1.0 |
| Loại hàng xóm gần (xa=1) chỉ đúng 0.647 | Chấm lại bằng float32; nếu 10 hàng tốt nhất nằm sát cuối danh sách ứng viên thì lấy thêm gấp đôi, lặp lại | 0.647 (3 ms) | 1.0 (10–12 ms) |
| Card hạ xung nhịp khi im | Luồng nền quét nhẹ mỗi 2–5 ms | 73–84 ms sau 1 s im | 4.7–5.6 ms (đuôi 10 ms) |

Cái giá phải trả:
- Không lọc: độ đúng tăng 0.984 → 0.997 nhưng độ trễ giữa tăng 2.3 → ~3.3–3.8 ms vì khoảng 2/3 câu phải lấy thêm ứng viên (ngưỡng "sát cuối" 0.25; ngưỡng 0.5 rẻ hơn nhưng chỉ đúng 0.95 ở xa=1; ngưỡng 0.1 đúng 1.0 nhưng đắt hơn).
- Giữ ấm card chiếm khoảng 40% thời gian card (mỗi 5 ms quét ~2 ms) và làm câu hỏi thật phải đợi tối đa ~2 ms. Chỉ nên bật khi agent hỏi thưa. Khóa xung nhịp bằng nvidia-smi cần quyền quản trị (lệnh bị từ chối), nên chưa thử. Xác nhận lúc nghỉ card ở mức P8, 210 MHz.
- Đường "ít hàng" dựa vào mẫu 1/64 của cột nên không bắt hết bộ lọc ít hàng (mẫu có thể thấy nhiều hơn thực tế); khi đó vẫn đúng nhưng chậm như cũ.
- Mức nghỉ làm card chậm chưa ổn định: có lần nghỉ 0.2 s đã chậm 72 ms, có lần chỉ chậm khi nghỉ 1 s.

## 8. Khoảng cách với Redis sau đợt nâng cấp 15/12/2026

Đã làm thêm (chi tiết `CSDL.md` mục 3a): lọc theo nhãn chữ/nhiều nhãn, ghép và/hoặc/không ngay trên card; hết hạn (TTL);
chương trình điểm tự viết chạy trên card; `min_score`, `group_by`, `diversity`, `exclude_ids`; `add_if_new`; card chỉ
được giữ ấm trong 10 giây sau câu hỏi gần nhất; quét CPU nhanh hơn 2–6 lần (máy không card). Đo ở 1 triệu vector (card
dùng chung nên nhiễu): các tính năng này đều trong khoảng 4–7 ms một câu, lọc phức tạp gần như không tốn thêm so với
không lọc (`CSDL.md`, mục 7, `results_features.json`). Redis đã đo lại ở mục 9 (cổng mạng, nhiều tiến trình người hỏi).

Sau đợt tối ưu đồng thời (cùng ngày; `CSDL.md` mục 7): 1 triệu vector 768 chiều, quét chính xác đạt ~870 câu/giây ở 8 luồng, ~1.430 ở 16, ~1.880 ở 32 (trước đó ~500–800 ở 8–16). Redis HNSW ở lần đo cũ là ~1.900–2.200 (gần đúng, 16 luồng tìm kiếm); **chưa đo lại cạnh nhau**.

Vì sao Redis nhanh ở đây: HNSW chỉ duyệt vài nghìn vector rồi dừng, còn SynVec chấm điểm cả 1 triệu (chính xác). Đã thử 3 cách đuổi
(`CSDL.md` mục 7, 15/12/2026): (1) tensor core cho nhân chấm điểm, giống hệt từng bit, nhanh hơn 1,6 lần ở lượt 16 câu nhưng
thông lượng cả hệ thống chỉ nhỉnh ~0–5% vì nhân chấm điểm không còn là điểm nghẽn; (2) tìm gần đúng theo cụm: ở 200.000 vector
không cấu hình nào nhanh hơn quét chính xác, vì mỗi lần gọi card đã tốn ~2 ms cố định, mỗi đoạn thêm ~1,2 ms; (3) chi phí
Python chỉ ~20% thời gian luồng, không hàm nào quá 5%. Muốn ngang Redis ở thông lượng cần giảm chi phí cố định mỗi lượt hoặc
chỉ mục đồ thị trên card; hai việc này chưa làm.

Còn thua Redis HNSW: thông lượng khi dưới 16 client hỏi cùng lúc, tốc độ ghi
(Redis tắt lưu đĩa), và chưa đo qua cổng mạng. Hơn Redis: lọc đúng và linh hoạt không cần chỉnh `ef`, dựng chỉ mục trong
vài giây, thuật toán chấm điểm tự thiết kế (có vòng lặp, rẽ nhánh) chạy ngay trên card cho mọi hàng; Redis chỉ có sẵn biểu thức
cố định trong truy vấn (chưa đối chiếu kỹ giới hạn của chúng).

## 9. Đo lại cạnh nhau qua cổng mạng (15/12/2026)

Cùng máy, 1 triệu vector 768 chiều, mỗi người hỏi một kết nối giữ nguyên, người hỏi ở 8 tiến trình riêng (`bench_redis_net.py` cho Redis, `bench_http.py` cho SynVec; số thô `results_redis_net.json`, `results_http.json`). Redis HNSW (M=16, ef 50/100) nhanh hơn SynVec chính xác khoảng 3–6 lần: ở 8 người 3.300–4.400 câu/giây so với 691; ở 32 người 3.700–6.000 so với 1.314; độ trễ một người 0,85–1,2 ms so với 5,3 ms. Đổi lại độ đúng Redis 0,94–0,98 (có câu chỉ đúng 4–7 trên 10), SynVec luôn 1,0. Số Redis cũ (~2.000) thấp hơn vì tiến trình người hỏi Python bị chặn, không phải Redis. Chi tiết và các thử nghiệm đi kèm ở `CSDL.md` mục 7 (cuối).
Kết luận: về thông lượng thuần, SynVec **chưa** cạnh tranh được Redis HNSW ở 1 triệu vector; lợi thế còn lại là đáp án chính xác, lọc đúng, ghi xong thấy ngay, chương trình điểm chạy trên card.

## 10. Cập nhật tốc độ nạp (17/12/2026)

Từ 17/12, lô nạp lớn (≥512 hàng và ≥1 MiB) chỉ ghi vector một lần (tệp `vectors_<G>.bin` cạnh `data.db`): nạp lô lớn 36.000 → ~65.000 hàng/giây (nhanh 1,8 lần), đĩa nhỏ hơn 25%, lô nhỏ không đổi; có sao lưu, chép sang máy khác, thử tắt ngang 100 lần không mất/sai dữ liệu (chi tiết `CSDL.md` mục 7). Khoảng cách tốc độ **ghi** với Redis (33 nghìn hàng/giây khi tắt lưu đĩa) vì vậy đã khép: SynVec nạp lô lớn có lưu bền nhanh hơn con số Redis tắt đĩa ở phép đo cũ (hai phép đo khác lô và khác ngày, chưa đo cạnh nhau cùng điều kiện). Số về thông lượng truy vấn ở mục 9 không đổi. Qdrant đã đo ở mục 11; Milvus chưa đo.

## 6. Bài học đo đạc

Số đo SynVec ban đầu nhiễu ~30 ms vì trong lúc đo, CPU tính đáp án chuẩn xen giữa các câu làm thẻ hạ xung nhịp. Phải tính đáp án chuẩn trước vòng đo. Đây cũng là nguồn gốc phát hiện mục 4.3.

## 11. Đo Qdrant cạnh nhau (17/12/2026)

Cùng máy, cùng 1 triệu vector 768 chiều, cùng 32 câu hỏi, cùng cách đo như mục 9 (`bench_qdrant_net.py`; số thô `results_qdrant_net.json`, `results_qdrant_load.json`). Qdrant 1.20.3 chạy trong Docker Desktop, gRPC, HNSW m=16, ef_construct=200 (như Redis), cấu hình mặc định, không tinh chỉnh, 8 đoạn dữ liệu (segment) do nạp để lại.

| | Qdrant ef=50 | Qdrant ef=100 | Redis HNSW ef=50 | SynVec chính xác |
|---|---|---|---|---|
| Độ đúng | 0,959 | 0,984 | 0,941 | 1,0 |
| 1 người: câu/giây (độ trễ giữa) | 259 (3,6 ms) | 134 (6,6 ms) | 1.055 (0,85 ms) | ~190 (5,3 ms) |
| 8 người | 422 | 247 | 4.386 | 691 |
| 32 người | 451 | 485 | 5.992 | 1.314 |

Nạp 1 triệu điểm: Qdrant 85 giây (~11.800 hàng/giây) rồi dựng HNSW 549 giây (Redis 482 giây; SynVec không cần dựng, nạp lô lớn ~65.000 hàng/giây có lưu bền). Qdrant tìm chính xác (exact=true): 147 ms/câu, SynVec 2,6 ms.

Kết luận: trong cấu hình mặc định này Qdrant **chậm hơn cả SynVec chính xác** về thông lượng (2–3 lần ở 8–32 người) và thua Redis xa. Hạn chế công bằng: Qdrant chạy qua Docker Desktop trên Windows (đĩa/mạng ảo), khách hàng là Python gRPC, chưa gộp đoạn dữ liệu, chưa thử lượng tử hoá (quantization) hay tăng thread; máy chủ Linux gốc có thể cho số tốt hơn nhiều. Đây là phép đo "như người dùng cài mặc định", không phải giới hạn của Qdrant.

## 12. Chỉ mục đồ thị trên card (17/12/2026)

SynVec nay có `graph=L` (gần đúng, mặc định tắt; cách dùng và giới hạn ở `CSDL.md` mục 3). Cùng cách đo qua cổng mạng như mục 9 và 11 (`bench_graph.py`, số thô `results_graph_net.json`):

| | SynVec graph=64 | SynVec graph=128 | Redis HNSW ef=100 (15/12) | Qdrant ef=100 |
|---|---|---|---|---|
| Độ đúng | 0,972 | 0,990 | 0,98 | 0,984 |
| Một người, độ trễ giữa | 1,9 ms | 3,2 ms | 0,85–1,2 ms | 6,6 ms |
| 8 người (câu/giây) | 1.774 | 1.242 | 3.300–4.400 | 247 |
| 32 người (câu/giây) | 2.079 | 2.636 | 3.700–6.000 | 485 |

Kết luận thẳng: hơn Qdrant cài mặc định, **vẫn thua Redis HNSW khoảng 1,5–3,5 lần**. Ở nhiều người hỏi, chỗ nghẽn là phần Python/HTTP của máy chủ. Phải dựng đồ thị ~3,5 phút (Redis 482 giây, Qdrant 549 giây) một lần; đồ thị được ghi xuống đĩa nên mở lại không phải dựng (nạp thêm khoảng 4–6 giây). Số Redis và Qdrant đo ở phiên khác, không chạy xen kẽ với lần đo này.
