# SynVec

CSDL vector: lưu bền bằng SQLite, tìm trên card NVIDIA hoặc CPU (kết quả giống hệt), tối đa 4096 chiều.

```
docker compose up -d
docker compose logs synvec        # lấy khoá quản trị (chỉ in một lần)
```

Tìm theo vector có bộ lọc, tìm theo từ khoá (BM25) và tìm lai (trộn hai bảng xếp hạng), không cần mô hình tạo vector. Chia nhóm theo miền (`partition_by`) giúp dữ liệu lớn hơn card vẫn trả lời nhanh khi hỏi có lọc (400 nghìn vector, card nhỏ: 119 → 8,6 ms, kết quả giống hệt).
Máy không card quét bằng mã máy (`synvec build-native`, kết quả giống hệt). Dữ liệu rất lớn có thêm ba cách tìm gần đúng, mặc định tắt: `graph` (chỉ mục đồ thị trên card, cần NVIDIA), `coarse` (chỉ mục 1 bit) và `probe` (gom cụm). Ở 1 triệu vector, `graph=64` đúng 97% và một người hỏi chỉ chờ 1,9 ms thay vì 3,9 ms.
Card NVIDIA, cài không qua Docker, cách dùng, giới hạn: [CSDL.md](CSDL.md).

## Giấy phép

[FSL-1.1-MIT](LICENSE): mã nguồn công khai, **không phải giấy phép nguồn mở theo nghĩa chuẩn**.

- Được: dùng nội bộ (kể cả trong công ty), sửa, chia sẻ lại, dạy học và nghiên cứu phi thương mại, làm dịch vụ cài đặt cho người đang dùng đúng giấy phép.
- Không được: đưa SynVec vào sản phẩm hoặc dịch vụ thương mại thay thế nó hay có chức năng tương tự (ví dụ bán lại, cho thuê trên đám mây).
- Mỗi bản tự chuyển sang giấy phép MIT sau 2 năm kể từ ngày công bố.
- Các bản đã công bố trước đây theo MIT vẫn giữ MIT.

Bản tóm tắt này chỉ để dễ hiểu; nội dung có hiệu lực là tệp [LICENSE](LICENSE).

---

# Thí nghiệm: truy vấn kiểu SQL trên SynBit so với SQLite (2026-12-13)

Cơ sở dữ liệu vector hoàn chỉnh (gói `synvec/`, cách dùng, cơ chế, giới hạn, số đo): xem [CSDL.md](CSDL.md).

Câu hỏi: nếu làm một lớp truy vấn SQL nhỏ chạy bằng SynBit (GROUP BY, JOIN, ORDER BY), nó có
nhanh hơn SQLite không, và nhanh trong điều kiện nào? Thư mục này tách riêng, không sửa thư viện.

## Cách chạy lại

```
cd H:\SynVec            # SynBit nằm ở H:\SynBit (đổi bằng biến SYNBIT_ROOT)
python sql_vs_synbit.py 100000 1000000 4000000        # CUDA
python sql_vs_synbit.py --backend vulkan 100000 1000000
```

Kết quả ghi ở `results_gpu.json`. Máy: RTX 4070, driver 610.88, SQLite 3.50.4, NumPy 2.5.4,
hạt giống 2026, trung vị 5 lượt sau 1 lượt làm nóng. Đơn vị mili giây.

## Dữ liệu và ba truy vấn

Bảng `orders(id, customer_id, amount, score)` n hàng và `customers(id, region)` n/100 hàng,
SQLite trong bộ nhớ, `id` là khoá chính (tức SQLite có chỉ mục khi ghép bảng).

- GROUP BY: `SELECT customer_id, COUNT(*), SUM(amount), MAX(amount) ... GROUP BY customer_id`
- JOIN: `SELECT COUNT(*), SUM(region) FROM orders JOIN customers ON customers.id = customer_id`
  (SynBit phải dựng đủ n cặp hàng rồi mới cộng, nên so không thiên về SynBit)
- ORDER BY: `SELECT id FROM orders ORDER BY score, id`

Mỗi kết quả của SynBit được so từng giá trị với SQLite trước khi tính giờ (sai là dừng).

Ba cách đo: **sqlite** (SQLite tự chạy), **resident** (cột đã nằm sẵn trên card, tính và đọc
kết quả về), **cold** (nạp đúng các cột cần từ SQLite sang NumPy, rồi tính).

## Kết quả (ms)

| n | truy vấn | sqlite | resident | cold (nạp + tính) |
|---|---|---|---|---|
| 100 nghìn | GROUP BY | 27 | 4,8 | 38 (nạp 33) |
| | JOIN | 11 | 1,9 | 26 (nạp 23) |
| | ORDER BY | 47 | 2,6 | 25 (nạp 23) |
| 1 triệu | GROUP BY | 1115 | 35 | 1545 (nạp 1405) |
| | JOIN | 541 | 52 | 1005 (nạp 881) |
| | ORDER BY | 1902 | 77 | 850 (nạp 786) |
| 4 triệu | GROUP BY | 5620 | 51 | 5520 (nạp 5419) |
| | JOIN | 3034 | 89 | 3836 (nạp 3755) |
| | ORDER BY | 9131 | 85 | 4030 (nạp 3919) |

## Kết luận

1. **Khi cột đã nằm sẵn trên card, SynBit nhanh hơn SQLite rất nhiều**: 4 triệu hàng thì
   GROUP BY ~110 lần, JOIN ~34 lần, ORDER BY ~107 lần. Từ 100 nghìn hàng đã nhanh hơn 6–18 lần.
2. **Nhưng nếu mỗi lần truy vấn đều phải nạp lại từ SQLite thì không lợi gì**: thời gian nạp
   (đọc từng hàng bằng Python rồi đổi sang mảng) bằng hoặc hơn cả thời gian SQLite tự tính.
   Nút thắt là đường nạp, không phải phép tính.
3. Hệ quả cho thiết kế: lợi chỉ có khi dữ liệu được **giữ dạng cột sẵn trên card** (nạp một
   lần, truy vấn nhiều lần) hoặc nạp thẳng từ tệp cột nhị phân (xem `results/fileio.md`),
   không qua SQLite. SQLite chỉ nên giữ vai trò nơi lưu và ghi, SynBit là bộ tính phân tích.

## Hạn chế và việc chưa làm

- Chỉ một máy, một card; Vulkan chưa đo ở thí nghiệm này (`--backend vulkan` có sẵn).
- Máy có lúc bị phiên khác dùng, nên số resident ở 1 triệu (35/52/77) dao động; xem như bậc độ lớn.
- Chưa đo SQLite có chỉ mục cho GROUP BY (DuckDB đã đo ở mục dưới); chưa có bộ phân tích câu SQL, chưa có WHERE/lọc, chưa đo bảng ghi liên tục.
- Cách nạp đang là `fetch` từng hàng qua Python; nạp tốt hơn (đọc trang SQLite thẳng, hoặc xuất
  cột ra tệp) chưa thử, nhưng khó nhanh hơn nhiều vì tự SQLite đã phải đọc từng hàng.

## Đối thủ mạnh hơn: DuckDB (đo 2026-12-13, `duckdb_vs_synbit.py`, DuckDB 2.0.1, máy 20 luồng)

Cột nằm sẵn trong DuckDB (bảng trong bộ nhớ) so với cột nằm sẵn trên card; kết quả được đối chiếu
từng giá trị. Máy có lúc bị phiên khác dùng nên số dao động (SynBit GROUP BY 4 triệu hàng ra 141 ms
ở lần này, 51 ms ở lần đo trước).

| n | truy vấn | DuckDB | SynBit (sẵn trên card) |
|---|---|---|---|
| 1 triệu | GROUP BY / JOIN / ORDER BY | 22 / 1,8 / 28 | 12 / 13 / 11 |
| 4 triệu | GROUP BY / JOIN / ORDER BY | 128 / 3,9 / 100 | 141 / 113 / 95 |
| 16 triệu | GROUP BY / JOIN / ORDER BY | 1860 / 27 / 1563 | 181 / 364 / 224 |

Đọc kết quả: lợi thế 34–110 lần so với SQLite **co lại còn 0–10 lần** khi gặp DuckDB. Từ ~16 triệu
hàng SynBit thắng GROUP BY (10 lần) và ORDER BY (7 lần); ở 1–4 triệu hàng hai bên ngang nhau; JOIN
DuckDB thắng hẳn (một phần do DuckDB chỉ cộng gộp, SynBit dựng đủ n cặp hàng). Vậy luận điểm "mạnh hơn
truyền thống" chỉ đúng với SQLite và với dữ liệu rất lớn; so với hệ cột hiện đại thì chưa đủ để làm lý do.

## 64 triệu hàng và ghi liên tục (đo 2026-12-13, `write_and_scale.py`, trung vị 3 lượt)

Cùng máy (RTX 4070 12 GB, DuckDB 2.0.1 20 luồng). Kết quả SynBit được đối chiếu với DuckDB trước khi đo.
Máy có lúc bị phiên khác dùng nên số dao động mạnh (cùng GROUP BY 16 triệu hàng của SynBit ra 80 ms ở lần
này, 208 ms ở lần khác; DuckDB 650 ms rồi 1400–1900 ms): dùng làm bậc độ lớn, không so từng ms.

| n | truy vấn | DuckDB | SynBit (sẵn trên card) |
|---|---|---|---|
| 16 triệu | GROUP BY / JOIN / ORDER BY | 648 / 31 / 1733 | 208 / 313 / 293 |
| 64 triệu | GROUP BY / JOIN / ORDER BY | 9314 / 119 / 6034 | 513 / 1418 / 1479 |

- **64 triệu hàng chạy được**, không hết bộ nhớ. Cột ở lại trên card ~1 GB (nvidia-smi); mức đỉnh khi
  sắp xếp chưa đo (bộ nhớ tạm đã trả lại trước khi đọc). Nạp 5 cột lên card: ~0,4–0,5 giây.
- GROUP BY hơn DuckDB ~18 lần, ORDER BY ~4 lần; JOIN vẫn thua ~12 lần (DuckDB không dựng đủ các cặp hàng).
- **Ghi liên tục (16 triệu hàng, 2 cột)**: nạp lại cả hai cột lên card chỉ ~27 ms; một truy vấn GROUP BY
  trên card ~80 ms. Cách "ghi ở máy rồi nạp lại cả cột" đã đủ rẻ: ~110 ms mỗi truy vấn kèm đợt ghi mới,
  vẫn nhanh hơn DuckDB. Cách "cột chính trên card + đợt mới ở máy, gộp bằng NumPy" ra đúng kết quả (đã
  kiểm) nhưng 200–650 ms với đợt 1 nghìn–1 triệu (có nhiễu), không hơn gì cách nạp lại ở cỡ này.
  DuckDB chèn đợt mới 1–8 ms (nhanh hơn nhiều) nhưng truy vấn xong vẫn 1,6–2,6 s.
- Với bảng đơn hàng, chưa đo ghi và đọc đồng thời, xoá/sửa bản ghi hay mất điện giữa chừng.

## Ghi và tìm vector cùng lúc

[Kết quả và cách chạy lại](GHI_VA_TIM_VECTOR.md) dùng dữ liệu Cohere thật. Một luồng ghi
vector mới vào SQLite và bổ sung phần mới lên card. Luồng tìm giữ nguyên số hàng được
phép đọc từ đầu đến cuối mỗi câu hỏi. Đây là thí nghiệm riêng cho bộ nhớ AI.

Tóm tắt (1 triệu vector, RTX 4070, ba vòng): mọi kết quả khớp NumPy độc lập ở đúng số hàng
đã công bố, recall@10 ≈ 0,985. Tìm vẫn ~5 ms (p50) khi đang ghi; ghi lô 64 đạt ~7,5–8 nghìn
hàng/giây (so ~9–10 nghìn khi không tìm), lô 1 hàng giảm từ ~1000 xuống ~430 hàng/giây.
Nút thắt ghi là SQLite `synchronous=FULL`, không phải card. Số liệu gốc: `results_concurrent.json`.

Nhiều agent cùng hỏi (1–16 agent, ghi lô 64 liên tục): vẫn đúng từng mã so NumPy. Từ 8 agent trở
lên, gom các câu hỏi vào một lượt quét nhanh gấp 2,5–3 lần (16 agent: ~700 so ~230–290 câu/giây,
độ trễ ~21 so 53–66 ms); với 1–4 agent xếp hàng từng câu tốt hơn hoặc bằng. Chi tiết:
[GHI_VA_TIM_VECTOR.md](GHI_VA_TIM_VECTOR.md), số liệu gốc `results_agents.json`.

Sửa và xoá khi đang tìm: ghi đè tại chỗ trên card **không an toàn** (85–91% lượt quét thấy hàng
nửa cũ nửa mới trong thử dồn dập). Cách dùng được: thêm bản mới + đánh dấu bản cũ theo số phiên
bản; đúng từng mã so NumPy ở mọi câu, ~8–10 nghìn thao tác/giây, tìm chậm thêm ~10–36% (độ trễ p50). Cần lấy
nhiều ứng viên hơn khi nhiều hàng bị xoá và dọn chỉ mục định kỳ (chưa đo). Chi tiết ở
[GHI_VA_TIM_VECTOR.md](GHI_VA_TIM_VECTOR.md), số liệu `results_updates.json`.

Dọn chỉ mục sau nhiều lần xoá: chỉ cần xoá 0,3% hàng nếu chúng là láng giềng của câu hỏi thì 64
ứng viên cố định không còn hàng sống nào, nên phải lấy thêm ứng viên cho tới khi đủ 50 sống
(vẫn đúng từng mã so NumPy). Gom hàng sống sang vùng mới trên card mất 14–49 ms cho 1 triệu hàng
(nhanh hơn dựng lại từ vector gốc 360–610 lần) và làm tìm nhanh hơn ~1,2–2,5 lần; làm được lúc
4 agent đang tìm mà mọi kết quả vẫn đúng. Chi tiết ở [GHI_VA_TIM_VECTOR.md](GHI_VA_TIM_VECTOR.md),
số liệu `results_compaction.json`.

Ít agent vẫn nhanh (flex): chọn nhân quét hẹp nhất (1/2/4/8 câu) đủ chứa số câu đang chờ.
1 agent nhanh bằng xếp hàng (5,9 ms thay vì 12,9 ms của gom cố định 8); từ 3 đến 8 agent nhanh hơn
xếp hàng 1,4–2,5 lần (8 agent: p50 74,5 → 29,6 ms) và hơn gom cố định 8; mọi câu trong 67.186 câu đều
đúng như NumPy. Ô 2 agent chưa kết luận được vì card dùng chung nhiễu. Chi tiết ở
[GHI_VA_TIM_VECTOR.md](GHI_VA_TIM_VECTOR.md), số liệu `results_agents_flex.json`.

Lọc theo cột kèm tìm vector (dữ liệu bảng): lọc trên card ngay sau khi chấm điểm luôn đúng và chỉ chậm hơn
không lọc 0,5–1,3 ms (3,0–3,8 so 2,4 ms, 1 triệu vector); tách sẵn phần theo cột chính nhanh hơn 2–4,5 lần
(0,6–1,7 ms) nhưng tốn thêm một bản cột (768 MB). Cách "tìm rồi bỏ hàng không thoả" thiếu hoặc sai khi bộ lọc
hẹp (19/32 câu đúng ở 0,1% hàng, 0/32 ở 36 hàng). Chi tiết ở [GHI_VA_TIM_VECTOR.md](GHI_VA_TIM_VECTOR.md),
số liệu `results_filtered.json`, mã `filtered.py`.

Dữ liệu nóng hay đọc từ SSD: chia ba tầng (card = quét 8 bit, RAM = xếp lại float32, SSD = kho bền + ảnh chụp);
xếp lại từ SSD tốn 7 ms (RAM 0,2 ms) và giới hạn ~150 truy vấn/s, nên đường tìm không được chạm SSD. Chi tiết ở
[PHAN_TANG_DU_LIEU.md](PHAN_TANG_DU_LIEU.md), số liệu `results_ssd_tier.json`, mã `ssd_tier.py`.

Ảnh chụp và khởi động nguội: lưu cột 8 bit ra SSD (769 MB, có CRC32, ghi nguyên tử, 1,4 s) rồi bật lại trong tiến trình
mới: trả lời câu đầu tiên sau ~1,0 s thay vì ~8 s dựng lại từ vector; RAM ấm đầy đủ sau ~2,5 s; kết quả khớp NumPy,
tệp hỏng/cắt cụt bị từ chối. Chi tiết ở mục 7 của [PHAN_TANG_DU_LIEU.md](PHAN_TANG_DU_LIEU.md), mã `snapshot_cold.py`,
số liệu `results_cold_start.json`.


## Đo đối đầu Redis 8
Trên 1 triệu vector thật: SynVec (2.6 ms, đúng 0.984) nhanh hơn Redis tìm chính xác ~90 lần nhưng chỉ ngang Redis HNSW; Redis HNSW hơn về thông lượng, SynVec hơn về thời gian dựng và lọc luôn đúng. Điểm yếu SynVec: lọc rất hẹp, và thẻ đồ họa chậm ~72 ms sau khi im 0.2 s. Từ 17/12, nạp lô lớn chỉ ghi vector một lần: ~65.000 hàng/giây (trước 36.000), đĩa nhỏ hơn 25%. Qdrant (mặc định, Docker/Windows) đo ngày 17/12: chậm hơn SynVec chính xác 2–3 lần ở 8–32 người; Milvus chưa đo. Chi tiết: [SO_VOI_REDIS.md](SO_VOI_REDIS.md).
