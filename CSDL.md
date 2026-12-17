# CSDL vector SynVec (gói `synvec/`)

Một CSDL lưu vector và tìm các vector gần nhất. Dữ liệu lưu bền bằng SQLite trên đĩa; phần tìm kiếm chạy trên
card NVIDIA (dùng nhân của SynBit), không có card thì chạy trên CPU với **kết quả giống hệt**.
Máy nào đã được kiểm chứng: [HO_TRO_PHAN_CUNG.md](HO_TRO_PHAN_CUNG.md).

Một máy, một tiến trình máy chủ cho mỗi thư mục dữ liệu. Chạy trên Windows và Linux (Linux mới thử trong
container Docker Desktop trên Windows, chưa thử trên máy Linux thật).

## 1. Cài và chạy

**Cách 1, Docker (một lệnh, không cần cài Python hay Rust):**

```
docker compose up -d
docker compose logs synvec        # khoá quản trị in ra một lần, lúc chạy đầu
```

Máy chủ nghe ở `http://127.0.0.1:7700`, dữ liệu nằm trong ổ Docker `data`. Muốn máy khác gọi được thì đặt
`SYNVEC_BIND=0.0.0.0` (đổi cổng: `SYNVEC_PORT`). Có card NVIDIA:

```
docker compose -f compose.yaml -f compose.gpu.yaml up -d
```

**Cách 2, cài thẳng bằng Python** (3.10 trở lên; cần có Rust/cargo vì lõi SynBit được dựng lúc cài):

```
pip install .                                  # tự tải SynBit từ GitHub
synvec init  --config cfg.json                 # tạo cấu hình, in khoá quản trị một lần
synvec serve --config cfg.json
```

Đang sửa mã thì không cần cài: đặt SynBit ở thư mục cạnh SynVec (hoặc biến `SYNBIT_ROOT`) rồi gọi
`python -m synvec ...`. Muốn tìm theo văn bản thì cần thêm torch và transformers (mục 9).

**Đoạn quét nhanh cho CPU (nên dựng nếu máy không có card; kết quả không đổi):** `synvec build-native` (hoặc
`python -m synvec build-native`). Cần `rustc`; Windows không có bộ liên kết MSVC thì lệnh tự cài bộ công cụ GNU của
Rust (cần mạng lần đầu). Thư viện đặt cạnh mã nguồn (`synvec/native/synvec_scan.dll`, Linux `libsynvec_scan.so`,
macOS `libsynvec_scan.dylib`); biến `SYNVEC_NATIVE_LIBRARY` chỉ tới chỗ khác. Docker tự dựng sẵn. Chưa dựng thì
quét bằng NumPy; `info` của bộ sưu tập cho biết đang dùng gì (`cpu_scan`: `native` hay `numpy`). Đóng exe bằng
PyInstaller thì thêm `--add-binary "<đường dẫn>/synvec_scan.dll;synvec/native"` (Linux dùng dấu `:`); tệp này chỉ cần
thư viện hệ thống của Windows.

`init` không ghi đè tệp đã có. Tệp `cfg.json` nó tạo ra:

```json
{ "root": ".../synvec-data", "host": "127.0.0.1", "port": 7700, "gpu": "auto", "tenants": { "default": { "keys": {} } } }
```

Thêm khoá hoặc dự án: `synvec newkey --config cfg.json --tenant demo --role admin` (cấu hình chỉ lưu bản băm).
`"gpu": "auto"` dùng card nếu có, không thì CPU; `null` là luôn chạy CPU; số là chọn card. Các mục khác xem đầu
tệp `synvec/server.py` (`backup_dir`, `max_batch`, `gpu_budget_mb`, `segment_rows`, `snapshot_every_s`,
`compact_ratio`, `keep_warm_ms`, `max_body_mb`, `socket_timeout_s`, `follow`). Máy chủ không tự mã hoá đường
truyền: khi mở ra ngoài máy phải đặt sau một cổng HTTPS.

Gọi từ Python:

```python
from synvec.client import Client
c = Client("http://127.0.0.1:7700", khoa)
c.create("kb", dim=768, columns=["nam", "xa"], normalize=True)
c.upsert("kb", [1, 2], vectors, columns={"nam": [2020, 2024], "xa": [0, 1]})
c.search("kb", q, k=10, filter={"nam": [2021, 2025]})
```

Hoặc dùng thẳng trong chương trình, không qua mạng: `synvec.Database(thư_mục)`.

## 2. Có gì

| Việc | Cách làm |
|---|---|
| Ghi, sửa, xoá | Trả lời xong là đã nằm bền trên đĩa (SQLite, ghi xuống đĩa thật mỗi lần). Lần tìm sau thấy ngay. |
| Tìm | Top k (tối đa 1000). Lọc theo khoảng trên cột số, theo nhãn chữ, theo nhiều nhãn; ghép được bằng và / hoặc / không (mục 3a). |
| Hết hạn (TTL) | Tạo bộ với `ttl=true`, ghi kèm `ttl_s` (số giây sống); hàng quá hạn không bao giờ lọt vào kết quả, được xoá hẳn ở lượt dọn nền (mục 3a). |
| Chấm điểm tự thiết kế | Quản trị đăng ký một hàm Python (tập con SynBit); chạy ngay trên card cho mọi hàng, không kéo dữ liệu về lớp ứng dụng (mục 3a). |
| Làm sạch kết quả | `min_score` (ngưỡng), `group_by` (mỗi giá trị cột một hàng), `diversity` (tránh kết quả trùng nhau), `exclude_ids` (bỏ hàng đã xem). |
| Ghi nếu chưa có | `add_if_new`: bỏ qua hàng đã có bản gần giống (mục 3a). |
| Văn bản | Lưu kèm mỗi vector và trả lại khi tìm; có mô hình thì ghi, tìm, xếp hạng lại thẳng bằng văn bản (mục 9). |
| Tìm từ khoá, tìm lai | Tìm theo chữ trong văn bản đi kèm (BM25), hoặc trộn với tìm theo vector; không cần mô hình (mục 9a). |
| Nhiều dự án | Mỗi khoá thuộc một dự án, chỉ thấy bộ sưu tập của dự án đó. |
| Quyền | `read` tìm; `write` thêm ghi/xoá; `admin` thêm tạo/xoá bộ, ảnh chụp, dọn, sao lưu; `replicate` cho máy bản sao. |
| Dữ liệu lớn hơn bộ nhớ card | Phần vượt hạn mức được chép lên card theo từng câu hỏi (chậm hơn, cùng kết quả). Chia nhóm theo miền (`partition_by`) giúp câu hỏi có lọc chỉ đụng đoạn cần, đoạn hay hỏi tự lên card (mục 3). |
| Sao lưu | Lúc máy chủ đang chạy: `POST /v1/collections/<tên>/backup`; lúc tắt: lệnh `backup` / `restore`. |
| Bản sao máy khác | Mục `follow` trong cấu hình: chép thay đổi theo số thứ tự; bản sao chỉ đọc. |
| Dọn hàng đã xoá | Tự làm khi hàng chết quá 30% (`compact_ratio`), vẫn phục vụ trong lúc dọn. |

## 3. Cơ chế (ngắn gọn)

- **Nguồn sự thật** là `data.db` (SQLite) cùng các tệp `vectors_*.bin` cạnh nó (vector của những lô ghi lớn). Chép tay dữ
  liệu đi nơi khác thì phải chép cả hai. Chỉ mục 8 bit, `vec_*.f32` và `snapshot.bin` chỉ là bản dựng lại được.
- **Mở lại sau khi bị tắt đột ngột:** đọc ảnh chụp (có kiểm CRC32) rồi áp các thay đổi mới hơn từ SQLite. Ảnh
  chụp hỏng hoặc không khớp thì dựng lại từ đầu.
- **Tìm:** chấm nhanh bằng điểm 8 bit để lấy ứng viên, rồi chấm lại bằng số thực 32 bit. Nếu kết quả cuối nằm
  sát đáy danh sách ứng viên thì tự lấy thêm. Đây là tìm **gần đúng rất cao**, không phải chính xác tuyệt đối.
- **Gộp câu hỏi (cho nhiều agent):** các câu đến cùng lúc được trả lời chung một lượt quét (tối đa `max_batch`, mặc
  định 16, cao nhất 16; cỡ lượt thật tự chọn theo số câu đang chờ). Không chờ cho đủ lô: chỉ có một người hỏi thì chạy ngay. Mỗi câu vẫn có bộ lọc và k riêng;
  kết quả giống hệt lúc hỏi từng câu. Đổi lại, card giữ thêm 4 byte cho mỗi hàng và mỗi câu trong lượt (1 triệu
  hàng, 8 câu: 32 MB; 16 câu: 64 MB).
- **Các lượt chạy gối nhau:** khi card đã chấm điểm chính xác, phần gộp ứng viên và chốt kết quả chạy ở luồng của
  người hỏi, ngoài khoá chung, trong lúc card quét lượt sau. Kết quả vẫn là của đúng thời điểm quét, kể cả khi có
  người ghi, xoá, dọn hoặc đóng bộ xen vào. Đường CPU và đoạn không giữ vector trên card thì làm như cũ.
- **Cỡ lượt tự chọn (từ 15/12/2026):** hàng chờ ngắn (không quá 12 câu) thì lấy tối đa 8 câu để hai lượt chạy gối
  nhau; hàng dài hơn thì lấy cả 16 để card làm một lượt lớn. Trước đây phải chọn tay giữa 8 (nhanh hơn khi 16–24 người
  hỏi) và 16 (nhanh hơn khi từ 32 người hỏi hoặc `search_many`); nay một mặc định lấy được cả hai. `max_batch` = 1 vẫn là
  hỏi từng câu. 32 câu một lượt không lợi hơn 16 (chờ card 10,9 so với 4,9 ms) nên không hỗ trợ.

- **Chia nhóm theo miền (`partition_by`, tuỳ chọn, đặt lúc tạo bộ, không đổi được sau đó):** chọn một cột (ví dụ
  khách hàng, loại tài liệu). Các hàng cùng giá trị cột đó nằm chung đoạn (tối đa 256 giá trị có đoạn riêng; giá trị
  thừa vào đoạn chung). Mỗi đoạn nhớ khoảng nhỏ nhất–lớn nhất của từng cột; câu hỏi có lọc bỏ qua cả đoạn nằm ngoài
  khoảng đó (không quét, không chép lên card). Bỏ qua chỉ khi **chắc chắn** không có hàng nào thoả, nên kết quả giống
  hệt từng bit với bộ không chia nhóm; cách xếp đoạn chỉ đổi tốc độ. Bộ cũ không có `partition_by` mở như trước; biên
  của đoạn không lưu riêng mà tính lại khi mở. Không chia nhóm mà dữ liệu tình cờ ghi theo từng miền thì biên cũng có ích.
- **Đoạn nóng lên card:** mỗi đoạn có "độ nóng" (số câu hỏi quét nó, giảm dần). Cứ 8 lượt trả lời, nếu một đoạn nằm ngoài
  card nóng gấp đôi (cộng 4) một đoạn đang trong card thì hai đoạn đổi chỗ (một đoạn nóng mỗi lần, để khỏi đổi qua đổi lại).
  Kết quả không đổi; chỉ đỡ phải chép đoạn lên card ở mỗi câu hỏi. Chỉ đổi chỗ trong cùng một bộ sưu tập.
### Ba cách tìm gần đúng (mặc định tắt, người hỏi tự chọn từng câu)

Không chọn gì thì kết quả y như trước. Đã chọn thì card, chép tạm và CPU vẫn cho kết quả giống hệt nhau, nhưng có thể
**sót** vài hàng đáng lẽ lọt vào top k. Số đo độ đúng và tốc độ: mục 7.

- **`coarse=N` (chỉ mục 1 bit).** Mỗi chiều chỉ giữ 1 bit (dấu), nhỏ bằng 1/8 chỉ mục 8 bit. Xếp mọi hàng theo số bit
  khác với câu hỏi, lấy N hàng đầu (ít nhất k, nhiều nhất 100.000) rồi chấm lại bằng số thực 32 bit. N càng lớn càng
  đúng, càng chậm. Chỉ mục 1 bit dựng ở lần hỏi `coarse` đầu tiên sau khi mở (không lưu vào ảnh chụp). Có ích nhất khi
  chỉ mục 8 bit không vừa card: bản 1 bit vừa thì câu hỏi không phải chép đoạn lên card nữa.
- **`probe=P` (gom cụm).** Quản trị gọi một lần `build_clusters(n)` (HTTP: `POST .../cluster {"clusters": n}`; bỏ trống
  thì `căn bậc hai số hàng / 4`, từ 2 đến 256; tối đa 1024; `0` là bỏ gom cụm). Máy tìm n tâm cụm trên một mẫu (k-means,
  hạt giống cố định) rồi xếp lại các hàng theo cụm như một lượt dọn, vẫn ghi và tìm được trong lúc đó; hàng ghi sau vào
  cụm gần nhất. Câu hỏi có `probe=P` chỉ quét P cụm có tâm gần nó nhất. Tâm cụm lưu trong `data.db` nên đi theo sao lưu.
  Không dùng được cho bộ đã chia nhóm theo cột (`partition_by`). Dữ liệu đổi nhiều so với lúc gom thì gọi lại.
  Bản sao không nhận cụm của máy chính: cần thì gọi `cluster` riêng trên bản sao.
  **`groups=G`** (khi gom: `build_clusters(n, groups=G)`, HTTP `{"groups": G}`): gộp các cụm gần nhau thành G đoạn
  lớn. Trên card mỗi đoạn tốn vài lần gọi card, nên 250 đoạn nhỏ làm tìm chính xác chậm tới 180 ms; gộp còn 16 đoạn thì
  còn 22 ms, và `probe` còn quét nhanh hơn và đúng hơn (quét cả đoạn chứa cụm được chọn). Hợp với card; CPU thì
  đoạn nhỏ lại hơi tốt hơn. Mặc định: mỗi cụm một đoạn. Số đo: mục 7.
- Dùng cả hai cùng lúc được (`probe` thu hẹp số cụm, `coarse` xếp sơ bộ trong các cụm đó). `graph` thì không dùng cùng.
- **`graph=L` (chỉ mục đồ thị trên card, kiểu CAGRA, 17/12/2026).** Quản trị gọi một lần `build_graph()` (HTTP:
  `POST .../graph {}`; bỏ bằng `{"drop": true}`). Mỗi hàng nối tới 32 hàng gần nó; câu tìm đi theo các đường nối thay vì
  chấm cả bộ, giữ L hàng tốt nhất (32–128) rồi chấm lại bằng số thực trên card (điểm trả ra giống hệt tìm chính xác,
  chỉ có thể sót hàng). Cần card NVIDIA. Ở 1 triệu vector: dựng khoảng 3,5 phút, tốn thêm 854 MB bộ nhớ card.
  - Đồ thị được **ghi xuống đĩa** (`graph.bin` trong thư mục bộ, 130 MB ở 1 triệu vector): mở lại máy chủ là nạp lại,
    không phải dựng (mở thêm khoảng 4–6 giây thay vì dựng 3,5 phút). Khi nạp, máy đối chiếu từng hàng trong đồ thị với dữ
    liệu hiện có; tệp hỏng hoặc dữ liệu đã bị xếp lại thì bỏ tệp và ghi lý do ở `info()["recovery"]["graph"]`. Không
    ghi được tệp (đĩa đầy...) thì đồ thị vẫn dùng được, `saved` là `false` và `save_error` nói vì sao. Sao lưu
    (`backup`) không kèm đồ thị: khôi phục xong phải dựng lại.
  - Câu có bộ lọc, chương trình điểm, `group_by`, `diversity`, k > 128 hoặc bộ có ttl **tự đi đường chính xác**.
  - Hàng ghi sau khi dựng được chấm thêm trực tiếp (tối đa 4.096 hàng); nhiều hơn, hoặc sau khi dọn / gom cụm, đồ thị
    bị bỏ và mọi câu quay về chính xác cho tới khi dựng lại. Xem `info()["graph"]`.

```python
c.cluster("kb")                                  # một lần, quyền admin
c.search("kb", q, k=10, probe=16)
c.search("kb", q, k=10, coarse=500)
c.build_graph("kb")                              # một lần, quyền admin; bộ lớn thì tăng timeout của Client
c.search("kb", q, k=10, graph=64)
```

Số đo (1 triệu vector 768 chiều thật, RTX 4070, qua HTTP, người hỏi ở 8 tiến trình riêng, `bench_graph.py`, số thô
`results_graph_net.json`; độ đúng = tỉ lệ trùng top 10 với đáp án số thực, 512 câu):

| | chính xác | graph=32 | graph=64 | graph=128 |
|---|---|---|---|---|
| Độ đúng | 0,999 | 0,929 | 0,972 | 0,990 |
| Độ trễ giữa, một người (ms) | 3,9 | 1,3 | 1,9 | 3,2 |
| Câu/giây, 1 người | 227 | 692 | 501 | 289 |
| 8 người | 908 | 1.938 | 1.774 | 1.242 |
| 16 người | 1.583 | 2.156 | 2.394 | 2.307 |
| 32 người | 2.150 | 2.360 | 2.079 | 2.636 |

Lợi rõ khi ít người hỏi (nhanh 1,3–3 lần). Ở 32 người gần như ngang chính xác: lúc đó phần Python/HTTP trên máy chủ mới
là chỗ nghẽn, không phải card; chênh lệch giữa các cột ở mức này nằm trong nhiễu. Bản đầu chấm lại ứng viên trên CPU
dưới khoá chung nên **chậm hơn chính xác** ở 16–32 người (graph=64 ở 32 người 1.052 câu/giây); chuyển chấm lại lên card
thì hết.

## 3a. Lọc theo nhãn, chương trình điểm chạy trên card, hết hạn (15/12/2026)

Mục tiêu: **việc nặng và việc "thiết kế thuật toán" xảy ra ngay trên card của máy chủ biên**, lớp ứng dụng chỉ gửi
câu hỏi và nhận top k, không kéo dữ liệu về để tự lọc, tự xếp hạng lại. Mọi thứ dưới đây giữ nguyên quy tắc cũ: kiểm
biên, ngân sách vòng lặp luôn bật; card, chép tạm và CPU cho kết quả giống hệt từng bit.

**Cột.** Khai báo lúc tạo bộ: `"nam"` (số nguyên 32 bit), `{"name": "ngon_ngu", "type": "text"}` (một nhãn chữ),
`{"name": "the", "type": "tags", "max": 3}` (tối đa 3 nhãn chữ). Dưới máy mọi cột đều là số nguyên: nhãn chữ được đánh
số thứ tự trong bảng `labels` của kho (không băm nên không đụng độ nhãn), nên bộ lọc chạy y như với cột số. Nhãn chưa
từng ghi thì không khớp hàng nào. Bản sao nhận cả bảng nhãn từ máy chính. `partition_by` dùng được với cột số và cột chữ.

**Bộ lọc** `{cột: điều kiện, ...}`: mọi điều kiện cùng đúng, thêm `"$or"`, `"$and"` (danh sách bộ lọc) và `"$not"`:

| Cột | Điều kiện |
|---|---|
| số | `5`, `[thấp, cao]`, `{"in": [1, 4, 9]}`, `{"not": ...}` |
| chữ | `"vi"`, `{"in": ["vi", "en"]}`, `{"not": "vi"}` |
| tags | `"a"`, `{"any": ["a", "b"]}`, `{"all": ["a", "b"]}`, `{"not": ...}` |

Phần là khoảng số hoặc bằng một nhãn đi đường nhanh (biên nhỏ nhất–lớn nhất của đoạn, bỏ cả đoạn không thể khớp).
Phần còn lại (OR, NOT, in, tags) được dịch thành mã hậu tố chạy bằng một nhân lọc **ngay trên card** (CPU: mặt nạ
NumPy, cùng kết quả). Giới hạn để nhân lọc luôn an toàn: sâu 12 tầng, 200 nút, 10.000 giá trị. Điều kiện sai hoặc
vượt giới hạn trả `BadRequest`, không làm hỏng câu khác trong cùng lô.

**Hết hạn (TTL).** `create(..., ttl=True)` thêm một cột ẩn `_expires`; `upsert(..., ttl_s=3600)` (một số cho cả lô, hoặc
mỗi hàng một số; hàng không có `ttl_s` thì không hết hạn). Hàng quá hạn bị loại khỏi mọi lần tìm như một điều kiện lọc
(không cần chờ dọn), luồng nền xoá hẳn chúng khi dọn. Mốc thời gian là giây từ 2025-01-01 (đủ tới khoảng 2093).

**Chương trình điểm.** Quản trị đăng ký một hàm; người hỏi gọi theo tên:

```python
col.set_program("moi", """
def score(sim: f32, gia: i32, ngay: i32, tran: i32, thuong: f32) -> f32:
    if gia > tran:
        return SKIP                  # loại hàng này
    return sim + thuong * f32(ngay)
""")
col.search(q, 10, {"loai": "ao"}, program="moi", args=dict(tran=500, thuong=0.01))
```

Hàm cuối trong mã là hàm chấm điểm; tham số `sim` là độ giống, tên trùng một cột thì nhận giá trị cột đó, tên khác do
người hỏi truyền trong `args`. Mã được dịch bằng chính trình dịch SynBit (tập con Python, không `exec`), mỗi hàng tối
đa 10.000 lần nhảy ngược; hết ngân sách (vòng lặp vô hạn) chỉ làm câu hỏi đó báo `BadRequest`, các câu khác trong lô
vẫn chạy. Tìm hai vòng như thường: vòng 1 chạy chương trình trên **mọi** hàng ngay trên card với `sim` ước lượng từ mã
8 bit rồi chọn ứng viên, vòng 2 chạy lại với `sim` chính xác; nên ngưỡng đặt trong chương trình áp lên số ước lượng,
muốn ngưỡng chính xác thì dùng `min_score`. Không dùng cùng `coarse`. Chia cho 0 ở số nguyên cho 0 (quy ước SynBit),
không phải lỗi. Chương trình lưu trong kho (đi theo sao lưu và bản sao), đổi hoặc xoá được lúc đang phục vụ.

**Làm sạch kết quả** (áp sau điểm chính xác, dùng được cùng chương trình và bộ lọc): `min_score` (chỉ giữ điểm ≥
ngưỡng), `group_by="cột"` (mỗi giá trị của cột chỉ giữ hàng tốt nhất; cột số hoặc chữ), `diversity=0..1` (chọn kiểu
MMR: càng lớn kết quả càng khác nhau; thứ tự trả về là thứ tự chọn), `exclude_ids=[...]` (bỏ các id đã xem, tối đa
10.000). Chúng được tính bên trong lượt tìm nên lấy đủ k hàng sau khi loại (không phải lấy dư rồi cắt ở phía ứng dụng).

**Ghi nếu chưa có.** `add_if_new(ids, vecs, min_score, same=["cot"], flt=...)`: bỏ qua hàng mà id đã có, hoặc đã có hàng
giống (điểm ≥ `min_score`) trong số hàng thoả `flt` và cùng giá trị các cột `same` (ví dụ cùng người dùng). Kết quả như
ghi lần lượt từng hàng, kể cả giữa các hàng trong cùng lô, và không người ghi nào chen vào giữa lúc tìm và lúc ghi.
Trả `{"added": [...], "duplicates": {id: id đã có}, "seq": ...}`.

**Giữ card không ngủ.** Trước đây luồng nền gọi card mỗi 5 ms mãi mãi (chiếm ~40% thời gian card). Nay chỉ gọi trong
`keep_warm_idle_s` (mặc định 10 giây) sau câu hỏi gần nhất; im lâu hơn thì ngừng để card nghỉ (đỡ điện), câu đầu tiên
sau đó chịu độ trễ khởi động (như mục 4.3 của `SO_VOI_REDIS.md`). `keep_warm_ms=0` tắt hẳn.

**Quét CPU nhanh hơn (cho máy không có card; kết quả không đổi).** Đoạn mã máy `synvec_select` chấm điểm, lọc và chọn
ứng viên trong **một** lượt đọc cột (không dựng mảng điểm cả đoạn), đọc xen 4 cột và đọc trước, dùng AVX-VNNI (dò lúc
chạy), thiếu thì AVX2, thiếu nữa thì vòng lặp thường. 1 triệu × 768 trên i5-13600K, DDR4-3200, p50: một câu
110 → 52 ms, k=100 165 → 66 ms, chỉ mục 1 bit `coarse=500` 57 → 21 ms, `search_many` 8 câu tính mỗi câu 83 → 14 ms, 8 người
hỏi cùng lúc 12 → 52 câu/giây; mã băm của mọi (id, điểm) giống nhau trước và sau
(`bench_cpu.py`, `results_cpu_scan.json`; đo trên mã trước khi thêm tính năng ở mục này, máy đang có việc khác chạy).
Một câu bị giới hạn bởi tốc độ đọc RAM (~23 GB/s: ~33 ms chỉ để đọc 768 MB), nên gộp nhiều câu vào một lượt đọc lợi hơn
hẳn. Lượt có chương trình điểm vẫn đi đường cũ (cần điểm của mọi hàng) nên không nhanh thêm.

**Chi phí đo được:** xem mục 7 ("Các tính năng mới ở 1 triệu vector").

## 4. Khi có sự cố

| Sự cố | Hành vi |
|---|---|
| Đĩa đầy, card lỗi giữa lúc cập nhật chỉ mục | Bộ sưu tập đánh dấu `stale`, không trả kết quả thiếu; tự dựng lại trước thao tác kế tiếp (chưa được thì trả lỗi 503). |
| Lỗi 500 khi ghi | Dữ liệu có thể đã bền nhưng chưa vào chỉ mục: gửi lại cùng id là an toàn. |
| Một bộ sưu tập hỏng | Máy chủ vẫn chạy, riêng bộ đó trả 503 cho tới khi người quản trị xoá (rồi khôi phục). |
| Bị giết giữa lúc tạo / khôi phục / xoá | Phần dở mang tên `data.new` hoặc `data.dropped`, được dọn ở lần mở sau. |
| Card hết bộ nhớ | Đoạn đó chuyển sang cách chép lên theo từng câu. |
| Hai tiến trình mở cùng thư mục | Tiến trình sau bị từ chối. |
| Phần mềm quét của Windows đang giữ tệp vừa ghi | Lệnh đổi tên được thử lại tối đa 2 giây (đo trên máy này: 5 trên 1500 lần bị từ chối, chờ lâu nhất 7 ms). |
| Nguồn của bản sao bị tạo lại hoặc khôi phục | Bản sao ngừng chép và báo lỗi; phải xoá bản sao để chép lại từ đầu. |

## 5. Quy tắc tên và giới hạn

- Tên dự án, bộ sưu tập, cột: chữ không dấu, số, `_`, `-`, dài 1–64. Tên dự án và bộ sưu tập chỉ khác hoa/thường bị từ chối (tên cột thì phân
  biệt hoa/thường); tên thiết bị của Windows (`con`, `nul`, `com1`…) không dùng được.
- `id` là số nguyên 64 bit (không nhận chuỗi). Cột lọc là số nguyên 32 bit, tối đa 60 cột.
- Tối đa 4096 chiều (đủ cho 1536 và 3072). Chỉ mục tốn chừng 1 byte mỗi chiều mỗi vector: 1 triệu vector 3072 chiều
  cần khoảng 3 GB bộ nhớ card. Tốc độ ở 1536 và 3072 chiều: xem mục 7. Độ giống: tích vô hướng, hoặc cosine khi `normalize=true` (không có khoảng cách Euclid).
- Mỗi vector kèm được một đoạn văn bản (không kèm JSON). Có tìm theo từ khoá và tìm lai (mục 9a). Cột lọc có ba
  loại: số nguyên, nhãn chữ (`text`) và nhiều nhãn (`tags`, mục 3a). Mỗi bộ tối đa 60 cột thật (cột `tags` tính theo số
  nhãn tối đa, `ttl` tính thêm 1); điều kiện lọc tối đa 12 tầng, 200 nút, 10.000 giá trị.
- Thang nén 8 bit chốt ở lô ghi đầu tiên (hoặc đặt `scale` khi tạo). Lô đầu quá ít hoặc không tiêu biểu thì nên đặt tay.
- Dùng trong cùng một tiến trình Python: nếu nhiều luồng hỏi dồn dập không nghỉ một bộ **đang rỗng**, việc ghi chậm hẳn
  (đo: ghi 100 hàng mất 10 giây với 12 luồng, có card; CPU 1,6 giây) vì câu hỏi trả về tức thì nên các luồng giành nhau
  khoá chung của Python. Bộ đã có dữ liệu thì không bị (ghi 1000 hàng 0,03 giây), nghỉ 1 ms giữa hai câu cũng hết.
  Chưa đo qua cổng mạng.
- Không chia dữ liệu ra nhiều máy, không tự chuyển sang máy dự phòng khi máy chính hỏng.
- Mặc định tìm bằng cách quét mọi hàng: thời gian tăng theo số hàng. Dữ liệu rất lớn thì dùng `graph` / `probe` /
  `coarse` ở mục 3 và chấp nhận kết quả gần đúng. Chỉ mục đồ thị phải dựng tay, chỉ phục vụ câu không lọc.

## 6. Kiểm thử

```
cd H:\SynVec
python -m unittest discover -s tests                    # có card
$env:SYNVEC_TEST_GPU="none"; python -m unittest discover -s tests   # chỉ CPU
```

135 kiểm thử (14/12/2026), đạt trên Windows có card (các mục mô hình thật bị bỏ qua). 16 ca mới ở `tests/test_approx.py`
(quét mã máy giống NumPy từng bit, `coarse`, `probe`) chưa chạy trong container Linux; bản trước đó (119 ca) đạt trong
container Linux không card (bỏ qua 9). Lần gần nhất chạy đủ cả mô hình thật thì dùng môi trường ở mục 9 và đặt biến
`SYNVEC_MODELS` trỏ tới thư mục chứa hai mô hình (lúc đó bộ kiểm thử còn ít ca hơn): đạt 70/70. `tests/reference.py` là cách tính độc lập, chậm mà rõ, để đối chiếu. `tests/test_faults.py` giữ lại các lỗi mà phiên kiểm tra độc lập đã tìm ra:

| Lỗi đã sửa | Trước khi sửa |
|---|---|
| Thông số tạo sai (scale = 0, segment_rows âm) | Máy chủ không khởi động lại được |
| Hai tên chỉ khác hoa/thường | Dùng chung một thư mục trên Windows, đè dữ liệu nhau |
| Lỗi giữa lúc cập nhật chỉ mục | Trả kết quả thiếu, kể cả sau khi khởi động lại |
| Vector giống hệt nhau | Điểm lệch bit cuối theo vị trí hàng, thứ tự khác giữa CPU và card |
| Bị giết giữa lúc khôi phục / tạo | Máy chủ không khởi động được, bản sao lệch |
| Xoá bộ trong lúc bản sao đang đọc | Xoá dở, còn dữ liệu ma |
| Đầu vào lạ | Lỗi 500 thay vì 400; lô ghi rỗng lỗi; thân gửi chia khúc bị đọc lẫn |
| Bị giết giữa lúc tạo / khôi phục / xoá bộ duy nhất của một dự án | Lần mở đầu tiên sau đó báo lỗi |
| Mở không thành | Không nhả khoá thư mục, mở lại trong cùng tiến trình bị từ chối |
| Lô rỗng gửi bằng thư viện gọi máy chủ | Lỗi 400 |
| `normalize` với số rất lớn / rất nhỏ; lô đầu toàn số cực nhỏ | Lưu thành vector toàn 0 hoặc chốt thang hỏng, không báo gì |
| Trên Linux, gửi thân quá cỡ | Bên gửi bị cắt giữa chừng, không đọc được mã lỗi 413 |
| Số chiều trên 1040 chạy CPU | Điểm 8 bit bị làm tròn, kết quả có thể lệch cách tính đối chiếu |
| Bên gọi khai thân dài mà không gửi | Kết nối treo mãi (nay trả 408 sau `socket_timeout_s`) |
| `refine` là chuỗi `"false"`, `search` nhận nhiều vector | Hiểu thành bật; lặng lẽ bỏ các câu sau |

## 7. Số đo

Máy: RTX 4070 12 GB (driver 610.88, dùng chung với ứng dụng khác), Windows 11, Python 3.14.5. Dữ liệu: 1 triệu
vector Cohere × 768 chiều, top 10.

### Đường đi card ↔ máy của một câu tìm và một lần ghi (`python bench_io.py --root <thư mục tạm>`, số thô `results_io.json`)

Mục tiêu: dữ liệu nằm lại trên card, mỗi thao tác chỉ chờ card **một lần**. Đo bằng cách đếm mọi lần chờ card, chép lên, chép xuống (1 triệu vector, 768 chiều, trung vị; card dùng chung với tiến trình khác nên số tuyệt đối nhiễu; băm kết quả `hits_sha` giống từng bit giữa hai bản).

| Thao tác | Trước (lần chờ / chép xuống / thời gian) | Nay |
|---|---|---|
| Tìm 1 câu | 4,9 / 110 KB / 8,1 ms | 1 / 13 KB / 4,8 ms |
| Tìm 1 câu có lọc | 5,2 / 123 KB / 8,3 ms | 1 / 13 KB / 4,0 ms |
| Tìm gộp 8 câu | 6,5 / 883 KB / 23,8 ms | 1 / 106 KB / 6,8 ms |
| Ghi 1 hàng | 3 lần chờ / 2,8 ms | 1 / 1,5 ms |
| Ghi 100 hàng | 3 lần chờ / 5,7 ms | 1 / 5,5 ms |

Cách làm: vector float32 của mỗi đoạn cũng nằm trên card, nên chấm lại điểm chính xác, chọn top-k và lọc đều xảy ra
trên card; máy chỉ nhận về vài chục hàng đã xếp. Ghi và xoá cập nhật thẳng cột 8 bit, cột lọc và bảng sống trên card
trong một lượt xếp lệnh. Đổi lại ghi chép lên nhiều byte hơn (100 hàng: 377 KB so với 77 KB) vì kèm cả vector float32.
Nếu card không đủ chỗ cho vector float32, đoạn đó tự quay về chấm lại trên máy (có ghi log), kết quả vẫn y hệt.
Chưa làm: ghi/xoá trong lúc đang dọn (compaction) vẫn đi đường cũ; phần chờ còn lại chủ yếu là thời gian quét thật trên card.

### Chia nhóm theo miền, dữ liệu lớn hơn card (`python bench_partition.py --root <thư mục tạm> --rows 400000 --budget-mb 160 --big-budget-mb 3000 --queries 120`, số thô `results_partition.json`)

400.000 vector 768 chiều, 16 miền xen kẽ khi ghi; mỗi câu lọc theo một miền, lệch: 80% vào 2 miền nóng. RTX 4070. Mã 8 bit
cả bộ chừng 310 MB. Kết quả hai cách (có/không chia nhóm) giống hệt từng bit trong cả hai hạn mức.

| Hạn mức card | Không chia nhóm | Chia nhóm theo miền |
|---|---|---|
| 160 MB (không chứa hết) | 118,8 ms (p95 183), đoạn duy nhất không vào card, chép cả bộ lên mỗi câu | **8,6 ms** (p95 19,8), 6/16 đoạn trên card, 15 đoạn bị bỏ qua mỗi câu, 2 lần đổi chỗ |
| 3000 MB (chứa hết) | 2,0 ms | 2,1 ms (không lợi, không hại) |

Lợi ích là khi dữ liệu lớn hơn card **và** câu hỏi có lọc theo miền; khi cả bộ vừa card thì không đổi. Chưa đo: nhiều
nghìn miền, miền phân bố đều (khi mọi miền đều "nóng" thì card nhỏ vẫn phải chép tạm), và phần đọc từ SSD nguội.

### Vector dài: 1536 và 3072 chiều (`python bench_dims.py --root <thư mục tạm> --dim 1536`, số thô `results_dims.json`)

1 triệu vector, dữ liệu **giả** (cụm Gauss chuẩn hoá, hạt giống 2026) nên độ đúng chỉ để tham khảo; tốc độ quét không phụ thuộc nội dung. Card dùng chung với ứng dụng khác.

| Số chiều | Chỉ mục 8 bit | Tìm 1 câu (p50) | Tìm gộp 8 câu (mỗi câu) | Độ đúng top-10 | Vector float32 trên card |
|---|---|---|---|---|---|
| 768 (Cohere, thật) | 0,7 GB | 4,8 ms | 0,9 ms | 0,984 | đủ |
| 1536 | 1,4 GB | 7,0 ms | 1,3 ms | 1,000 | đủ |
| 3072 | 2,9 GB | 32,0 ms | 5,5 ms | 1,000 | chỉ 1/3 đoạn |

Ở 3072 chiều, bản float32 (12 GB) không vừa card nên hai trên ba đoạn chấm lại điểm trên máy; thời gian tìm 1 câu vọt
lên (32 ms) chủ yếu vì vậy, còn quét 8 bit vẫn nằm trên card. Kết quả không đổi, chỉ chậm hơn. Muốn nhanh hơn ở
chiều rất dài cần card lớn hơn hoặc ít vector hơn. Ghi nạp: 7.600 hàng/giây ở 1536, 4.300 ở 3072.

**Chấm lại từ ổ SSD, đọc song song.** Vector float32 vốn nằm trong tệp trên ổ và hệ điều hành giữ phần nóng trong RAM.
Khi một câu hỏi phải chấm lại hơn 16 hàng nằm ngoài card, SynVec đọc các hàng đó cùng lúc bằng 16 luồng (chỉ để hệ
điều hành nạp vào bộ nhớ đệm, không đổi byte nào) thay vì để từng lỗi trang đọc nối đuôi nhau. Đo 1 triệu vector 3072
chiều, 3 đoạn, không đoạn nào có float32 trên card: tìm 1 câu 17,0–17,4 → 15,5–16,5 ms (3 lượt xen kẽ tắt/bật; một lần đo
trước, khi bộ nhớ đệm nguội hơn, được 19–21 → 15 ms), kết quả giống hệt khi tắt. Máy đo có 48 GB RAM nên tệp 12 GB
gần như nằm sẵn trong bộ nhớ đệm; trên máy ít RAM, ổ nguội, lợi ích dự kiến lớn hơn nhưng chưa đo được. Phần lớn
thời gian vẫn là quét 8 bit trên card (~12 ms), nên đây là cải thiện nhỏ, không đổi bậc. Chạy lại: `python bench_prefetch.py --root <thư mục tạm>`.

### Nhiều agent hỏi cùng lúc (`python bench_agents.py --root <thư mục tạm>`, số thô `results_db_agents.json`)

Mỗi agent hỏi liên tục, trộn 9 kiểu lọc. "Có ghi" = đồng thời ghi rồi xoá ~930 hàng/giây. 0 câu trả lời sai so với
lúc hỏi một mình. "Từng câu" = `max_batch` 1, "gộp" = 8. Đơn vị câu/giây (trong ngoặc: thời gian chờ giữa, ms).
RTX 4070, đo ngày 15/12/2026.

| Agent | Thư viện: từng câu → gộp | Qua mạng: từng câu → gộp | Qua mạng, có ghi: từng câu → gộp |
|---|---|---|---|
| 1 | 401 → 402 | 329 → 325 | 299 → 297 |
| 4 | 407 → 609 | 400 → 584 | 338 → 502 |
| 8 | 391 → 974 | 389 → 903 | 311 → 735 |
| 16 | 389 → **1.435** (41 → 11) | 366 → **1.217** (43 → 13) | 302 → **935** (52 → 16) |

Gộp câu cho khoảng **3–3,7 lần** nhiều câu hơn khi 16 agent cùng hỏi; một agent thì không đổi. Mỗi ô là một lượt
5 giây trên máy dùng chung, nên coi sai số khoảng ±15%.

Riêng phần cho các lượt chạy gối nhau (cùng `max_batch` 8, thư viện, ba lượt đo xen kẽ cũ/mới, kết quả giống từng
bit, số thô `results_batch_overlap.json`): 1 agent 282 → 283; 8 agent 799 → 969; 16 agent 1.206 → 1.493; 32 agent
1.173 → 1.406 câu/giây (tức thêm khoảng 14–24%).

### Nhiều người hỏi cùng lúc ở 1 triệu vector 768 chiều (`python bench_concurrency.py`, số thô `results_concurrency.json`, 15/12/2026)

Luồng Python trong một tiến trình, hỏi liên tục 1 triệu vector (RTX 4070 dùng chung, nên coi sai số ±10–15%). Đơn vị câu/giây.

| Luồng | Chính xác | Chính xác + lọc | 1 bit, lấy 500 ứng viên | Cụm, probe=8 |
|---|---|---|---|---|
| 1 | 227 | 287 | 76 | 106 |
| 4 | 474 | 553 | 858 | 112 |
| 8 | 868 | 896 | 1.325 | 114 |
| 16 | 1.429 | 1.446 | 1.405 | 105 |
| 32 | 1.876 | 1.718 | 1.738 | 106 |

Ba thay đổi cho kết quả này (kết quả trả về giống hệt từng bit):
1. **Người dẫn lượt làm nốt việc của cả lượt** (chọn ứng viên, chấm lại, chốt) ở một luồng, ngoài khoá, thay vì mỗi
   người hỏi tự làm và tranh nhau GIL. Chi phí chốt một câu giảm 2,1 → ~0,3 ms khi 16 luồng; 16 luồng ~1.040 → ~1.340.
2. **Cỡ lượt tự chọn** (mục 3). So xen kẽ với cỡ cố định 8 (`bench_batch_cap.py`, `results_batch_cap.json`, trung vị 3 vòng):
   8/12/16 luồng ngang nhau (864/1.123/1.388 so 865/1.185/1.405); 24 luồng 1.391 → 1.509; 32 luồng 1.382 → 1.794.
3. **Đóng gói mã 1 bit bằng `np.packbits`** thay vòng lặp Python 192 lần mỗi câu (~2,6 ms CPU): đường 1 bit khi 16
   luồng từ ~250 lên ~1.400 câu/giây.

Kết quả âm: **đường cụm (probe) không nhanh hơn quét chính xác trên card này** (~105–120 câu/giây ở mọi số luồng, vì 250
đoạn nhỏ cần khoảng 33 lần chạy nhân và 74 lần chép lên card cho mỗi câu, gộp lô không giúp). Vì vậy không bật gần đúng
mặc định khi tải cao: nó vừa làm đổi kết quả vừa chậm hơn. Cụm chỉ đáng dùng khi dữ liệu lớn hơn bộ nhớ card hoặc chạy CPU.
Trần của card: một lượt 16 câu chờ khoảng 8,9 ms (~1.800 câu/giây); nhân chấm điểm do SynBit biên dịch (không dùng tensor
core) nên bị giới hạn bởi tính toán và băng thông.

### Tensor core, tìm gần đúng theo cụm và chi phí Python (15/12/2026, số thô `results_tensor.json`, `results_probe.json`, `results_card_breakdown.json`)

**Tensor core cho phép chấm điểm 8 bit (`synvec/tensor.py`, `tests/test_tensor.py`).** Với lượt từ 16 câu trở lên
(card có tensor core, sm_80 trở lên), nhân chấm điểm dùng lệnh `mma` 8 bit thay cho dot4. Là phép cộng số nguyên nên điểm
**giống hệt từng bit** nhân dot4 (kiểm thử đối chiếu, gồm bộ lọc, hàng ngoài phạm vi, và kích thước bộ đệm khai sai → lỗi
mã 1, không đọc/ghi). Đặt `SYNVEC_TENSOR=0` để tắt. Trên 1 triệu × 768, một mình nhân chấm điểm (trung vị, ms):

| Cỡ lượt | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| dot4 | 1,69 | 1,72 | 1,75 | 1,85–1,90 | 2,94–2,97 | 7,71 |
| tensor core | 1,68 | 1,69 | 1,72 | 2,50–2,53 | 1,84–1,85 | 1,98 |

Lượt 8 câu trở xuống tensor core **chậm hơn** (chỉ có 1 ô mma mỗi hàng, không bù được chi phí), nên chỉ dùng từ lượt 16 câu
(`MMA_MIN_WIDTH`). Lượt 16 nhanh hơn 1,6 lần, lượt 32 nhanh hơn 3,9 lần; nhờ đó cỡ lượt tối đa nâng được tới 32
(`max_batch` 1–32; mặc định vẫn 16).

Nhưng **đo từ đầu đến cuối chỉ nhanh hơn rất ít**, vì nhân chấm điểm chỉ là một phần của mỗi lượt (còn chọn ứng viên, chấm
lại float64, chép kết quả về, tranh khoá card). Câu/giây, trung vị 3 vòng xen kẽ (`bench_tensor.py`):

| Luồng | dot4, lượt ≤16 | tensor core, lượt ≤16 | tensor core, lượt ≤32 |
|---|---|---|---|
| 1 | 243 | 247 | 242 |
| 8 | 859 | 853 | 851 |
| 16 | 1.394 | 1.411 | 1.404 |
| 24 | 1.508 | 1.568 | 1.805 |
| 32 | 1.829 | 1.862 | 1.800 |

Ngang nhau trong sai số (±10%), trừ 24 luồng với lượt 32 (+15%) mà 32 luồng lại không lặp lại (khoảng 1.440–1.800). Kết
luận: tensor core đúng và nhanh hơn ở mức nhân, nhưng **không phải điểm nghẽn của thông lượng** ở 1 triệu vector; lợi ích
sẽ lớn hơn khi chiều dài vector hoặc số vector tăng (phần quét chiếm nhiều hơn). Không đổi mặc định.

**Tìm gần đúng theo cụm (`bench_probe.py`, 200.000 × 768, 2 giây mỗi ô).** Quét chính xác một đoạn: 469 câu/giây (1 luồng),
1.544 (16 luồng). Gom cụm rồi tìm có `probe`:

| Số đoạn (groups) | probe=1 | probe=2 | probe=4 | probe=8 | chính xác trên cụm |
|---|---|---|---|---|---|
| 112 (mỗi cụm một đoạn) | 0,58 / 651 | 0,71 / 381 | 0,84 / 244 | 0,93 / 164 | 59 |
| 32 | 0,69 / 689 | 0,80 / 513 | 0,90 / 376 | 0,97 / 294 | 226 |
| 8 | 0,83 / 700 | 0,89 / 657 | 0,95 / 606 | 0,99 / 557 | 594 |

(Mỗi ô: độ trùng 10 kết quả đầu với kết quả chính xác / câu giây ở 16 luồng.) **Không cấu hình nào nhanh hơn quét chính xác
một đoạn (1.544 câu/giây, độ trùng 1,0).** Lý do: một lần gọi nhỏ trên card đã tốn ~2 ms cố định (chạy nhân, chép, đồng bộ,
chốt kết quả) trong khi quét cả 200.000 vector chỉ ~0,4 ms; probe=1 đọc 1/100 dữ liệu mà vẫn ~500 câu/giây ở 1 luồng, và mỗi
đoạn thêm phải trả lại chi phí cố định đó (đo ~1,2 ms mỗi đoạn mỗi câu, từ 469 → 97 câu/giây khi 1 → 8 đoạn). Gộp cụm thành ít đoạn hơn giúp (112 → 8 đoạn:
164 → 557 câu/giây ở probe=8) nhưng vẫn thua quét chính xác. Ước lượng: probe chỉ có thể thắng khi thời gian quét lớn hơn chi
phí cố định, tức vài chục triệu vector trở lên (chưa đo). Kết luận giữ nguyên: ở ≤1 triệu vector quét chính xác trên card là
đường nhanh nhất **và** đúng; muốn đuổi kịp HNSW của Redis ở quy mô này cần chỉ mục đồ thị, không phải thêm cụm.

**Chi phí Python (lấy mẫu mỗi 1 ms, 200.000 vector, 16 luồng, ~1.000 câu/giây, 1,3 nhân CPU).** ~80% thời gian của các
luồng là chờ người dẫn lượt/card; phần còn lại: chuẩn hoá và lượng tử hoá câu hỏi ~10%, người dẫn lượt (card + chốt) ~6%, gộp
ứng viên ~3%. Không có hàm Python nào chiếm hơn ~5%; trần tăng còn lại nhờ chuyển sang Rust khoảng 10–15% và phải giữ đúng
phép tính float để kết quả không đổi, nên chưa làm. Điểm nghẽn thật vẫn là khoá card (~92% bận ở 32 luồng).

### Một người dùng (`python bench_db.py`, số thô `results_db.json`, 14/12/2026)

| Việc | Đo được |
|---|---|
| Nạp 1 triệu vector (lưu bền, lô 10.000) | 41 giây (~24.000 hàng/giây) |
| Tìm không lọc / có lọc, thời gian chờ giữa | 3,3 ms / 2,4–7,4 ms |
| Độ đúng top 10 so với tính chính xác bằng số thực | 0,997–1,0 (câu tệ nhất 0,9) |
| Ghi đè 100 hàng khi đã có 1 triệu | giữa 11 ms, 95% dưới 65 ms |
| Mở lại từ ảnh chụp / dựng lại từ đầu | 1,4 giây / 22 giây |
| Dung lượng đĩa | 8,2 GB (dữ liệu gốc 3 GB) |
| **Dữ liệu không vừa card** (chép lên theo từng câu) | **349 ms**, chậm hơn khoảng 100 lần |
| Chạy CPU | 830 ms |

Vậy trên card 12 GB, tốc độ vài ms chỉ giữ được khi chỉ mục còn nằm trong card (khoảng 0,8 GB cho 1 triệu vector
768 chiều). Cách chép lên theo từng câu chỉ để không bị từ chối phục vụ, không phải để chạy nhanh.

### Tìm gần đúng: gom cụm và chỉ mục 1 bit (`python bench_approx.py --root <thư mục tạm> --rows 400000 --queries 60`, số thô `results_approx.json`, 14/12/2026)

400.000 vector 768 chiều, top 10, i5-13600K (20 luồng) và RTX 4070. "Độ đúng" là tỉ lệ top 10 trùng kết quả chính xác.
Mọi dòng đều được script kiểm: kết quả giống hệt từng bit giữa card, CPU mã máy và NumPy; tìm chính xác không đổi
sau khi gom cụm.

| Cách tìm (dữ liệu gom 158 cụm) | CPU mã máy | CPU NumPy | Card | Độ đúng |
|---|---|---|---|---|
| Chính xác | 43 ms | 374 ms | 116 ms* | 1,0 |
| `probe=4` | 4,6 ms | 15,5 ms | 3,7 ms | 0,80 |
| `probe=16` | 10 ms | 49 ms | 13 ms | 0,96 |
| `probe=64` | 21 ms | 181 ms | 51 ms | 0,998–1,0 |

\* Ở đây card chậm hơn CPU vì 158 đoạn nhỏ, mỗi đoạn một lần gọi; tìm không gom cụm trên một đoạn lớn thì card nhanh hơn.
Dữ liệu không gom cụm, một đoạn: chính xác 21,5 ms (CPU mã máy, nhanh 12,8 lần so với NumPy 275 ms); `coarse=100`
8 ms / 0,91; `coarse=500` 10,8 ms / 0,98; `coarse=2000` 22 ms / 0,997 (CPU mã máy). Card giới hạn 300 MB
vẫn chạy đúng (đoạn không vừa thì chép lên theo nhu cầu), chậm hơn 10–60%.
Dựng: nạp 16 giây, chỉ mục 1 bit dựng lần đầu 1 giây, gom cụm 10 giây.

### Tìm gần đúng ở 1 triệu vector (`bench_approx.py --rows 1000000 --queries 40`, số thô `results_approx_1m.json`, 14/12/2026)

Cùng máy và cùng cách đo như trên; mọi dòng vẫn giống hệt từng bit giữa card, CPU mã máy và NumPy. 250 cụm.

| Cách tìm | Card (đủ chỗ) | Card chỉ 300 MB | CPU mã máy | Độ đúng |
|---|---|---|---|---|
| Không gom cụm, chính xác | **3,2 ms** | 129 ms | 53 ms | 1,0 |
| Không gom cụm, `coarse=500` | 4,5 ms | 8,5 ms | 22 ms | 0,99 |
| Gom cụm, chính xác | 159 ms | 286 ms | 92 ms | 1,0 |
| Gom cụm, `probe=4` | 4,4 ms | 9,6 ms | 5,6 ms | 0,81 |
| Gom cụm, `probe=16` | 13,6 ms | 26 ms | 10,4 ms | 0,97 |
| Gom cụm, `probe=64` | 49 ms | 86 ms | 28 ms | 0,998 |

Cần biết: gom cụm chia dữ liệu thành 250 đoạn nhỏ, nên tìm **chính xác** trên card chậm hơn 50 lần (3,2 → 159 ms) vì mỗi
đoạn tốn vài lần gọi card. Vậy chỉ gom cụm khi định dùng `probe`; cần tìm chính xác nhanh thì đừng gom cụm. Gom cụm
cũng làm CPU chậm hơn (53 → 92 ms), nhưng nhẹ hơn nhiều so với card.
**Gộp cụm thành ít đoạn (`groups`)**, cùng dữ liệu, card (độ đúng đo trên 100 câu so với tìm chính xác):

| Cách gom | Chính xác | `probe=4` | `probe=16` | `probe=64` |
|---|---|---|---|---|
| 250 đoạn (mặc định) | 181 ms | độ đúng 0,80 | 15,3 ms / 0,97 | 54 ms / 1,0 |
| `groups=40` | 39 ms | 0,90 | 10,5 ms / 0,985 | 25 ms / 1,0 |
| `groups=16` | **22 ms** | 0,93 | **8,5 ms / 0,99** | 18 ms / 1,0 |

Trên card, dữ liệu gom cụm nên dùng `groups` chừng 16; bản chạy bench đầy đủ: `results_approx_1m_groups16.json`. Chạy bench đầy đủ (card 12 GB): chính xác 17,7 ms, `probe=16` 6,7 ms / 0,99. Nhưng khi card chật (chỉ 300 MB, đoạn lớn không vừa phải chép tạm) thì chậm hơn: `probe=16` 69 ms so với 26 ms của 250 đoạn nhỏ; chỉ dùng `groups` khi các đoạn lớn nằm vừa card.

Dựng: nạp 42 giây, chỉ mục 1 bit 2,7 giây, gom cụm 18,5 giây. Thử chọn số cụm quét theo khoảng cách tới tâm (thay vì
số cố định) không tốt hơn: cùng số hàng phải quét thì độ đúng bằng hoặc thấp hơn, nên không đưa vào.

### Các tính năng mới ở 1 triệu vector (`python bench_features.py`, số thô `results_features.json`, 15/12/2026)

1 triệu × 768 (Cohere), card, bộ có cột `g` (0..9), `lang` (chữ: vi 50%, en 30%, fr 15%, de 5%), `tags` (1–3 nhãn trong
20) và `ttl`; 32 câu hỏi thật × 3 lượt, k=10, hạt giống 2026; "8 người" = 8 luồng hỏi liên tục 5 giây. RTX 4070 **dùng
chung** (lúc đo card đang ở mức tải 64% do ứng dụng khác), i5-13600K, Windows 11. Hai lần chạy đầy đủ cho cùng thứ tự
kết luận; bảng là lần 2 (`results_features.json` chỉ giữ lần này); lần 1 trong ngoặc khi khác nhiều:

| Câu hỏi | p50 (ms) | p95 (ms) | 8 người (câu/giây) |
|---|---|---|---|
| thường | 4,3 (5,6) | 5,9 | 688 (503) |
| lọc số `g=3` (đường nhanh) | 4,6 | 7,7 | 764 |
| lọc chữ `lang=vi` / `de` | 5,3 / 4,1 | 7,8 / 6,8 | 655 / 860 |
| tags có `t3` hoặc `t7` | 4,2 | 5,8 | 717 |
| OR: `g=1` hoặc `lang=fr` | 5,5 | 7,5 | 647 |
| NOT `lang=vi` | 4,2 | 5,6 | 645 |
| loại 1000 id đã xem | 4,8 | 6,7 | 494 |
| `min_score` | 4,4 | 6,3 | 479 |
| `group_by="g"` | 10,5 (5,1) | 28 (7,1) | 357 (617) |
| `diversity=0,5` | 7,4 (6,4) | 9,0 | 276 (249) |
| chương trình điểm (loại `g>6`, thưởng) | 6,0 | 8,5 | 627 |
| chương trình + OR + loại id | 5,6 | 7,9 | 386 |
| `add_if_new` 100 vector (đều đã có) | 84 ms cả lô | | |

Đọc số: bộ lọc OR/NOT/chữ/tags chạy ngay trên card nên **gần như không tốn thêm** so với không lọc (cùng khoảng 4–6 ms,
chênh nhỏ hơn nhiễu); chương trình điểm thêm khoảng 1–2 ms; `diversity` tốn thêm vì chọn kiểu MMR chấm lại nhiều vòng
bằng số thực (khoảng +2–3 ms, thông lượng 8 người giảm còn ~270 câu/giây). So với bản đo Redis (HNSW ef=50 2,0 ms, ef=200
3,9 ms; FLAT chính xác 225 ms; 16 client HNSW 2175 câu/giây) thì độ trễ một câu vẫn cùng bậc ms, nhưng
**thông lượng nhiều client vẫn thua HNSW** ở 8–16 người hỏi.

Hạn chế của số đo này (nói thẳng): card đang chạy việc của ứng dụng khác nên mọi số nhiễu cỡ ±1–5 ms; bản đo một client
năm trước trên cùng bộ dữ liệu ra 2,6 ms khi card rảnh, nên các số trên **không so thẳng được** với bảng đó. Hai lần
chạy lệch nhau nhiều ở `group_by` (5,1 so với 10,5 ms) và thông lượng, nên chỉ nên tin thứ tự độ lớn, không tin chênh
lệch dưới 2 ms. Bộ đối chứng "không cột" chạy xen kẽ trong lần 2 ra 8,7 ms so với 4,4 ms của bộ có cột: ngược
chiều mong đợi, do nhiễu card và bộ thứ hai nạp sau (không kết luận được gì từ cặp này). Redis không được đo lại lần này
(dựng HNSW mất ~11 phút), so với số đo cũ ở `SO_VOI_REDIS.md`. Chưa có số đo qua cổng mạng HTTP.

### Qua cổng mạng, đối đầu Redis cạnh nhau, mở nhanh, 8 triệu vector, RAM (15/12/2026)

Cùng máy, cùng ngày, 1 triệu vector 768 chiều, top 10, người hỏi chạy ở 8 tiến trình riêng, mỗi người một kết nối giữ nguyên, mỗi ô 5 giây × 3 lượt lấy trung vị. Card dùng chung với ứng dụng khác nên số nhiễu ±10–20%.

**Qua HTTP** (`python bench_http.py --rows 1000000 --gpu 0 --clients 1,8,16,32 --workloads search`, số thô `results_http.json`, nhãn `windows_gpu_1m_15-12`; vector gửi dạng base64): 1 người 180 câu/giây (p50 5,3 ms); 8 người 691 (p50 11,7 ms); 16 người 975 (p50 15,9 ms); 32 người 1.314 (p50 23,7 ms, p99 35,9 ms). So với gọi thẳng trong tiến trình (~1.430 ở 16 luồng, ~1.880 ở 32) thì cổng HTTP làm giảm thông lượng khoảng 30%. Lần đo cũ: 419 câu/giây ở 8 người.

**Redis 8 HNSW cùng cách đo** (`python bench_redis_net.py`, số thô `results_redis_net.json`; HNSW M=16, EF_CONSTRUCTION=200, dựng 482 giây; Redis chạy trong Docker, cổng localhost; câu hỏi là 32 vector Cohere thật):

| số người hỏi | SynVec HTTP (chính xác, độ đúng 1,0) | Redis HNSW ef=50 (độ đúng 0,94) | Redis HNSW ef=100 (độ đúng 0,98) |
|---|---|---|---|
| 1 | 180 câu/giây, p50 5,3 ms | 1.055, p50 0,85 ms | 709, p50 1,2 ms |
| 8 | 691, p50 11,7 ms | 4.386, p50 1,6 ms | 3.312, p50 2,1 ms |
| 16 | 975, p50 15,9 ms | 3.770, p50 3,4 ms | 4.101, p50 3,3 ms |
| 32 | 1.314, p50 23,7 ms | 5.992, p50 4,4 ms | 3.744, p50 7,1 ms |

Kết luận thẳng: **Redis HNSW nhanh hơn SynVec khoảng 3–6 lần** ở 1 triệu vector (số cũ ~1.900–2.200 của Redis bị chặn bởi chính tiến trình người hỏi Python nên thấp hơn thật). Đổi lại SynVec trả đáp án chính xác 100%, còn Redis ở ef=100 sót ~2% kết quả (có câu chỉ đúng 7/10). Phần chênh lớn nhất là độ trễ một người hỏi (5,3 ms so với 0,9–1,2 ms): HTTP + một lượt card cố định ~2–3 ms. Khoảng cách này chưa đóng được; gọi thẳng trong tiến trình thì khoảng cách còn 1,5–3 lần.

**Mở lại nhanh** (`python bench_reopen.py`, số thô `results_reopen.json`): ảnh chụp 780 MB của 1 triệu vector. Trước đây mở mất trung vị 3,1 giây (2,5–4,8), nay 2,0 giây (1,7–2,9), chạy xen kẽ 10 lần mỗi bản, tiến trình mới mỗi lần. Cách làm: tính CRC32 song song nhiều luồng (ghép bằng `crc32_combine`), ánh xạ tệp thay vì đọc cả tệp vào RAM, dựng bảng id→vị trí rẻ hơn. Định dạng tệp không đổi (ảnh chụp cũ vẫn mở được); ảnh chụp cụt hoặc hỏng vẫn bị từ chối và dựng lại từ SQLite (`tests/test_snapshot_load.py`). Chưa đổi sang định dạng cột đơn của nhóm SynBit (dự kiến ~0,75 giây, `H:/SynBit/results/snapshot_columns.md`) vì phải đổi định dạng tệp.

**8 triệu vector** (`python bench_scale.py --copies 8`, số thô `results_scale.json`; dữ liệu tổng hợp: 8 bản Cohere, mỗi bản hoán vị chiều khác nhau; ~65 GB đĩa; card còn ~8 GB trống nên không chứa hết, phần còn lại đi qua PCIe): nạp 1.046 giây (~7.600 hàng/giây), chụp ảnh 68 giây, gom cụm mỗi cấu hình 580–640 giây. Quét chính xác: 33 câu/giây một người (p50 28,6 ms), 110 câu/giây ở 16 luồng. Gom cụm 16 nhóm, dò 4 nhóm: độ đúng 1,0, p50 8,8 ms một người (nhanh 3,3 lần), 125 câu/giây ở 16 luồng (nhanh ~13%); dò 1 nhóm: độ đúng 0,989 ở p50 9,9 ms. Gom 32 nhóm: độ đúng giảm (0,87 ở dò 1, 0,99 ở dò 4) và quét chính xác rơi xuống 1,2 câu/giây vì 32 đoạn không còn nằm hết trên card. Nghĩa là: **từ ~8 triệu, gom cụm bắt đầu thắng về độ trễ một người (khác với ≤1 triệu, nơi nó không thắng), nhưng thông lượng nhiều người vẫn bị chặn ở ~100–125 câu/giây** vì card phải nạp lại dữ liệu qua PCIe; muốn hơn cần card nhiều VRAM hơn hoặc nén vector. Chưa thử 10–50 triệu thật vì đĩa (65 GB cho 8 triệu) và VRAM.

**RAM của tiến trình** (`python bench_memory.py`, số thô `results_memory.json`, 1 triệu × 768): có card: đang dùng 4,0 GB (riêng 5,8 GB), trong đó ~3 GB là trang của tệp vector float32 hệ điều hành giữ tạm khi tải lên card (không phải vùng nhớ riêng, hệ điều hành thu lại được khi thiếu RAM); không đổi sau khi hỏi 16 luồng. Không card: đang dùng ~1 GB (riêng 1,6 GB) và chỉ 116 câu/giây. Vậy "3 GB float32 trong RAM" không phải bộ nhớ riêng; chưa làm lựa chọn hạ độ chính xác xếp lại (float16) vì nó đổi kết quả, nếu làm phải là công tắc lúc chạy, mặc định tắt.

**Vì sao chậm: đo lại từng chỗ (15/12/2026, lượt 2).** Hai phát hiện, một sửa được, một là trần của thiết kế hiện tại.

1. *Đọc trước vector bằng 16 luồng khi dữ liệu đã nằm trong bộ nhớ đệm* (sửa). Bước chấm lại chính xác ở đường CPU gọi `prefetch_rows`: đẩy ~14 việc cho nhóm luồng để làm ấm bộ nhớ đệm cho ổ SSD. Khi vector đã nằm sẵn trong bộ nhớ đệm (trường hợp thường gặp) nó không làm ấm thêm gì mà tốn ~1 ms mỗi câu và giành GIL (cProfile: 0,40 trên 0,63 giây cho 300 câu). Nay `prefetch_rows` đọc thử 3 hàng rải đều và đo thời gian; cả 3 nhanh hơn `COLD_READ_NS` (40 µs) thì bỏ qua, một hàng chậm thì đọc song song như cũ. Kết quả không đổi (chỉ làm ấm bộ nhớ đệm, không đổi byte nào; `tests/test_dims.py::test_parallel_prefetch_changes_no_result` và 3 bài mới ở `tests/test_concurrency.py`). Đo (`H:/SynVec-work/prof/p.py`, 1.000 hàng, không card, 1 luồng): 1,37 → 0,40 ms/câu (3,4 lần). Không card, 200.000 × 768 (`cpu.py`, xen kẽ bản cũ/mới): 1 luồng 103 → 118 câu/giây, 16 luồng 292 → 441–475 (+50%). Có card ở 1 triệu vector qua HTTP (`results` 3 vòng xen kẽ, `H:/SynVec-work/http_prefetch.json`): 1 người 182 → 212 câu/giây (p50 5,07 → 4,32 ms), còn 8/16/32 người không đổi trong nhiễu (639/1011/1275 so với 658/1038/1302): trên card, chấm lại float32 đã làm ngay trên card nên không đi đường này.
2. *Trần thật của nhiều người hỏi trên card* (chưa sửa). Đo trong tiến trình, 200.000 × 768, 16 luồng, 1.750 câu/giây: 82% thời gian tường nằm trong khoá card. Trong khoá: `finish` (chờ card tính) 48%, `fetch` (kéo kết quả về) 12%, `scores` + `queue` (xếp lệnh) 20%. Tức ~1/3 thời gian giữ khoá là phần máy chủ xếp lệnh và kéo kết quả, lúc đó card rảnh. Lượt sau không thể bắt đầu vì chỉ có một bộ vùng nhớ (`SLOTS`). Muốn gối được phải nhân đôi vùng nhớ ở `kernels.py` (lượt N+1 xếp lệnh khi lượt N đang chờ/kéo kết quả); trần lý thuyết ~1,4 lần ở 200.000 hàng, nhỏ hơn ở 1 triệu vì phần card tính chiếm nhiều hơn. Chưa làm: đổi vùng nhớ dùng chung giữa các lượt có nguy cơ sai kết quả, và card này đang dùng chung với ứng dụng khác nên khó đo lợi ích dưới 15%. Máy chủ HTTP không phải điểm nghẽn: lệnh `health` đạt ~12.000 yêu cầu/giây.

**Đệm kết quả cho câu hỏi lặp (15/12/2026, lượt 3; `python bench_cache.py`).** Mỗi bộ sưu tập nhớ `result_cache` kết quả gần nhất (mặc định 4096, `0` = tắt; cấu hình server cùng tên). Khoá = vector câu hỏi + k + bộ lọc + `refine/coarse/probe` + mọi tuỳ chọn (`exclude_ids`, `min_score`, `program`, `args`, `group_by`...). Kết quả trả về **giống hệt** lần tính trước, không phải gần đúng: mọi thay đổi (ghi, xoá, dọn, gom cụm, đặt/bỏ chương trình, đổi cấu hình) tăng một số phiên bản của bộ sưu tập và làm các kết quả cũ không còn dùng được. Một kết quả chỉ được cất khi phiên bản không đổi từ lúc bắt đầu tính tới lúc cất, nên người hỏi không bao giờ thấy kết quả cũ hơn lần ghi đã xong. Bộ có `ttl` không đệm (kết quả đổi theo giờ). Mỗi lần trả là bản sao nên người gọi sửa thoải mái. Đệm có khoá riêng, không dùng khoá chỉ mục, nên câu trúng đệm không phải chờ người ghi. `searches` trong `info()` vẫn đếm cả câu trúng đệm; lượt quét (`scans`) và độ nóng của đoạn chỉ tính câu thật sự quét. Đo (200.000 × 768, card, 16 luồng, `bench_cache.py`): câu không lặp 1.240–1.340 câu/giây, bằng khi tắt đệm trong nhiễu đo (0–7%, chi phí là tạo khoá và sao chép kết quả); 2.000 câu khác nhau hỏi lặp: 10.900 câu/giây (~8 lần); 200 câu khác nhau: 14.600 (~11 lần, đã hết đường qua card nên chỉ còn phần Python). **Chỉ có lợi khi có câu hỏi lặp y hệt** (hỏi lại cùng một câu, tác nhân thử lại, bảng điều khiển); vector hỏi luôn mới thì không được gì. Kiểm thử: `tests/test_cache.py` (13 bài: phiên bản, bản sao, từng loại thay đổi, từng tuỳ chọn thuộc khoá, ghi đồng thời không trả kết quả cũ). Các bài đếm lượt quét hoặc hàng chờ (`test_batch.py`, hai bài ở `test_programs.py`, `test_partition.py::test_hot_segment_moves_onto_the_card`) chạy với `result_cache=0` vì chúng cố ý hỏi lặp để quan sát bộ gộp; còn lại cả bộ chạy với đệm bật (247 bài đạt), là phép thử tốt cho việc đệm không trả cũ.

**Phép nhân float64 trên card mở vòng, và vì sao chưa gối lượt (15/12/2026, lượt 3).** Hồ sơ 200.000 × 768, 16 luồng: một lượt trên card tốn ~2,7 ms, gần nửa là chờ card xong (`finish`), phần xếp lệnh nằm trong khoá card. Đo riêng từng bước (một luồng, 1 đoạn): chấm lại float64 (`EXACT_PTX`) tốn ~0,6 ms vì mỗi luồng card chạy vòng tuần tự, mỗi vòng chờ nạp bộ nhớ rồi mới nhân–cộng. Đã mở vòng 8 phần tử: nạp 8 cặp trước, rồi nhân–cộng **đúng thứ tự cũ** (`mul.rn` rồi `add.rn`, không gộp FMA, không đổi thứ tự cộng) nên kết quả giống hệt từng bit; phần dư (< 8 phần tử) chạy vòng đơn. Đo lại: ~0,6 ms → ~0,15 ms cho bước này. **Nhưng đo trọn vòng (`lock.py`, 16 luồng) vẫn 1.680 câu/giây, trong nhiễu so với 1.760 trước đó**: card dùng chung với ứng dụng khác nên thời gian chờ quét điểm (1–8 ms, dao động) lấn át phần tiết kiệm 0,5 ms. Giữ lại vì đúng bit, rẻ, và có lợi khi card rảnh. Kiểm thử: cả bộ 247 bài đạt; thêm `test_dims_around_the_unrolled_block_match_reference` (chiều 1, 3, 7, 8, 9, 15, 16, 17). **Chưa gối lượt N+1 lên lượt N** (đã phân tích, không làm): cần nhân đôi mọi bộ đệm (`res`, `exact`, `gm`, `q`, `bounds`, `want`) và ô trạng thái lỗi riêng cho mỗi lượt (ô chung bị `begin()` của lượt sau xoá, làm hỏng quy tắc "lỗi chạy chỉ làm hỏng đúng câu của nó"), `d_scores` mỗi đoạn lại dùng chung với bộ nhớ nới ứng viên, và luồng mặc định làm bản chép D2H phải chờ kernel lượt sau. Lợi tối đa ~1,3 lần trên card dùng chung, rủi ro cao; hướng thử tiếp theo là đưa phần đọc khung HTTP sang Rust (đã thử, xem đoạn dưới: không có lợi).

**Đưa phần đọc khung HTTP sang Rust: đã làm, đo, không có lợi nên không giữ (15/12/2026, lượt 4).** Nghi vấn: qua HTTP 16 người hỏi chỉ đạt ~1.130–1.240 câu/giây so với ~1.700 khi gọi thẳng trong tiến trình (−30%), và một lượt trên card tốn 4,2–4,9 ms thay vì 2,7 ms. Nghi do luồng xử lý ổ cắm của Python tranh GIL với luồng đang xếp lệnh card. Đã viết thử một "làn nhanh" (`front.rs`, chỉ dùng thư viện chuẩn): mỗi kết nối một luồng Rust đọc phần đầu và thân theo Content-Length ngoài GIL, gọi Python đúng một lần cho mỗi yêu cầu (cùng `parse_head`, `admit`, `answer`, `observe`), còn yêu cầu lạ (thân chia khúc, `Expect`, phần đầu/thân quá lớn hoặc chậm, sai khung) trả nguyên kết nối cùng byte đã đọc cho vòng phục vụ cũ của Python. Bộ kiểm tra cú pháp và kẻ gửi chậm của `test_server.py` chạy lần lượt với làn bật và tắt đều đạt (32 bài), kể cả từ chối trước khi nhận thân, thân đến chậm, trả chỗ kết nối. **Nhưng thông lượng không tăng**: 200.000 × 768, card, 16 người hỏi, đo xen kẽ bật/tắt: tắt 1.164 và 1.133, bật 1.171 và 1.069 câu/giây; lượt trên card vẫn ~5 ms (tắt 4,5–4,8; bật 5,0–5,3); bộ sưu tập nhỏ (1.000 hàng, CPU) và `health` cũng không nhanh hơn (bật chậm hơn ~5%). Kết luận: phần tranh GIL không đến từ ổ cắm mà từ công việc Python của mỗi yêu cầu chạy song song với luồng đang giữ khoá card. **Đính chính (16/12/2026):** lượt đo này dùng tải `search`, vốn đã gửi vector nhị phân `vector_b64` (không phải mảng JSON 768 số; mảng JSON là tải `search_json`), nên "đọc JSON 768 số" không phải thủ phạm đã đo được. Thân yêu cầu chỉ là vỏ JSON nhỏ chứa một chuỗi base64; phần Python còn lại mỗi yêu cầu là giải base64, tạo mảng, kiểm tra/xếp hàng, dựng JSON trả lời. Đã đo từng bước, xem đoạn "Đo từng bước một yêu cầu" (16/12/2026).

**Đo từng bước một yêu cầu (16/12/2026).** 200.000 × 768, RTX 4070, tải `search` (`vector_b64`), đệm kết quả tắt, `H:/SynVec-work/prof/steps.py 200000`, 2 vòng. Một người hỏi: tìm (card + kết quả) 1,70–1,90 ms mỗi câu; mọi bước khác cộng lại ~0,17 ms: đọc phần đầu 18 µs, kiểm khoá 10, nhận thân 9, đọc vỏ JSON 10, giải base64 12, dựng JSON trả lời 20, ghi số đo 6, gửi trả lời 46. Không bước nào đủ lớn để viết lại bằng Rust mà thấy lợi. 16 người hỏi: qua HTTP 2.465/2.701 câu/giây, cùng xử lý nhưng không qua ổ cắm 3.194/2.918, gọi thẳng `search` 3.630/3.411.

**Thủ phạm lớn là Windows bóp tốc độ tiến trình nền (EcoQoS).** Cùng bài đo, cùng máy, chỉ bỏ lệnh xin chạy đủ tốc độ (`steps.py 200000 --as-is`): HTTP 16 người 1.082/1.146, không ổ cắm 1.484/1.458, gọi thẳng 1.834/1.617; chạy lại bản đủ tốc độ ngay sau đó: HTTP 2.540/2.654. Tức là các mốc "~1.150 qua HTTP, ~1.700 gọi thẳng" ở trên là số đã bị bóp. Kết luận bật/tắt làn Rust so trong cùng điều kiện bị bóp và chưa đo lại ở đủ tốc độ. `bench_http.py` từ nay xin đủ tốc độ cho máy chủ và người hỏi (một lượt kiểm: 1.959 câu/giây, p50 7,3 ms); số `bench_http` cũ trên Windows không so thẳng với số mới.

**`synvec serve` tự xin đủ tốc độ (16/12/2026).** Mặc định bật; tắt bằng `"full_speed": false` trong tệp cấu hình (laptop, muốn tiết kiệm điện). Mã: `synvec/fullspeed.py`, gọi ở đầu `server.serve`; Windows từ chối thì ghi nhật ký và vẫn phục vụ. Đo trên máy chủ thật không bọc gì thêm (`H:/SynVec-work/prof/serve_ab.py`, 200.000 × 768, RTX 4070, 16 người hỏi, 5 giây, xen kẽ 2 vòng): tắt 1.172/1.182 câu/giây (p50 12,3/13,0 ms), bật 2.192/1.708 (p50 6,9/7,8 ms). Chưa đo mức tốn điện thêm. Đã bỏ mã khỏi kho để không giữ độ phức tạp vô ích; bản đã thử (mã, bài kiểm thử, bản vá) lưu ở `H:/SynVec-work/front-lane/`. Các thử nghiệm âm tính khác cùng vấn đề: đặt `sys.setswitchinterval` 0,5 ms / 0,1 ms làm tệ hơn (cả trong tiến trình); đổi `cuLaunchKernel`/`cuMemcpyHtoDAsync` sang `PyDLL` (giữ GIL) không đổi (1.164/1.152 so với 1.242/1.161 câu/giây). Vì vậy đo `bench_http.py` mặc định tắt đệm kết quả (`--cache` để bật) — mỗi người hỏi quay vòng 32 câu nên đệm sẽ chỉ đo tốc độ đọc đệm. Redis HNSW vẫn nhanh hơn 3–6 lần ở 1 triệu vector (tìm gần đúng, còn SynVec tìm chính xác).

**Hai điểm nghẽn ngoài đường đọc thuần (16/12/2026, đã sửa).**
1. *Ảnh chụp từng chặn mọi câu tìm của bộ đó*, vì `_write_snapshot` giữ `self.lock` suốt lúc ghi tệp, tính CRC và fsync
   (việc nền chụp mỗi 60 giây nếu có ghi mới, kể cả một hàng). Nay khoá chỉ giữ để chốt trạng thái: chép cờ/cột của các
   hàng đã có, giữ tham chiếu tới mã 8 bit (hàng dưới `used` không bao giờ bị ghi lại); ghi tệp và fsync chạy ngoài khoá.
   Tệp `snapshot.bin` giống bản cũ từng byte. Kiểm thử: `tests/test_snapshot_online.py`.
2. *Ghi lẻ từng không gộp fsync*: mỗi `upsert` một giao dịch SQLite `synchronous=FULL` riêng. Nay các `upsert` đang chờ
   cùng lúc được ghi chung một giao dịch (tối đa 4.096 hàng), và vẫn chỉ trả lời sau khi đã ghi bền. Hai lời gọi trùng id
   không vào chung nhóm; cột sai chỉ hỏng lời gọi của nó; giao dịch chung lỗi thì ghi lại từng lời gọi. Kiểm thử:
   `tests/test_group_commit.py`. Người ghi một mình không nhanh hơn: muốn nhanh thì gửi theo lô.

Số đo, RTX 4070, 768 chiều, gọi trong tiến trình, đủ tốc độ, bản cũ và bản mới chạy xen kẽ:

| | Trước | Sau |
|---|---|---|
| Câu tìm chậm nhất khi đang chụp ảnh (1 triệu hàng, 8 luồng hỏi, 2 lượt) | 4.050 / 2.708 ms | **28 / 72 ms** |
| Câu tìm chậm nhất khi không chụp, để so | 22–39 ms | 13–38 ms |
| Ghi 1 hàng/lần, 16 người (bộ nhỏ, trung vị 5 lượt) | 1.642 hàng/giây | **7.654 hàng/giây** |
| Ghi 1 hàng/lần, 16 người (bộ 1 triệu hàng, 2 lượt) | 941 / 910 hàng/giây | **5.203 / 2.773 hàng/giây** |
| Ghi 1 hàng/lần, 1 người (bộ nhỏ, trung vị 5 lượt) | 1.955 hàng/giây | 1.970 hàng/giây |

Chạy lại: `python -X utf8 stalls.py 1000000` và `python -X utf8 writers_ab.py` trong `H:/SynVec-work/prof` (biến
`SYNVEC_DIR` chọn bản cần đo). Tốc độ fsync trên máy này dao động gần 5 lần giữa các lúc đo, nên chỉ so các lượt xen kẽ.

**Câu tìm đứng khi dọn và khi nạp lô lớn (16/12/2026, đã giảm).** Đo từng bước thấy các nguyên nhân sau, và cách sửa:

1. *`mmap.flush` của Python trên Windows giữ GIL suốt lúc ghi đĩa*, nên mọi luồng khác đứng (đo: flush 681 ms thì luồng
   khác đứng 681 ms; `os.fsync` 967 ms chỉ làm luồng khác đứng 3 ms). Đây là phần lớn của cú đứng vài giây khi dọn. Nay
   gọi `FlushViewOfFile` qua `ctypes` (nhả GIL). Linux vẫn dùng `mmap.flush`, chưa đo trên Linux.
2. *Nới một đoạn* từng flush cả đoạn và gọi `truncate`, mà trên Windows `truncate` ghi số 0 thật xuống đĩa (384 → 768 MB:
   flush 145 ms + truncate 237 ms). Nay không flush khi nới, và kéo dài tệp bằng ánh xạ (5 ms, dữ liệu nguyên vẹn).
   Memmap cũ không bị đóng lúc nới nên khoá `remap` cũ không còn cần.
3. *Nới xong từng tải lại cả đoạn lên card* trong khi giữ khoá (đoạn 1 triệu chỗ: 949 ms). Nay chép từ vùng cũ sang vùng
   mới ngay trên card (`Database._grow_on_card`); card không đủ chỗ cho cả hai vùng thì quay về cách tải lại.
4. *Nén lô sang 8 bit* (73–80 ms mỗi 20.000 hàng) từng chạy trong khoá chỉ mục. Nay lô từ 2.048 hàng được nén trước,
   song song với giao dịch SQLite.
5. *Đóng các đoạn cũ sau khi dọn* từng làm trong khoá và có flush. Nay bỏ ngoài khoá, không flush (tệp sắp bị xoá).
6. *Nạp hàng không có chữ* từng chạy một lệnh `DELETE` trên bảng FTS cho từng hàng (38–60 ms mỗi 20.000 hàng). Nay bảng
   FTS đang rỗng thì bỏ qua.

Kết quả tìm và tệp ảnh chụp giống bản cũ từng byte (nạp 300.000 × 128, xoá, dọn, trên card; so băm bằng
`H:/SynVec-work/prof/same_answers.py`). Kiểm thử: `tests/test_stalls.py`; cả bộ 273 bài đạt, 6 bỏ qua.

600.000 × 768, RTX 4070, Windows 11, 8 luồng hỏi, lô 20.000, bản cũ và bản mới chạy xen kẽ, 3 cặp (cặp đầu đo trước khi
thêm mục 6):

| | Trước (3 lượt) | Sau (3 lượt) |
|---|---|---|
| Câu tìm chậm nhất khi đang dọn | 4.869 / 1.130 / 4.389 ms | **703 / 473 / 765 ms** |
| Câu tìm chậm nhất khi đang nạp lô | 234 / 193 / 224 ms | **96 / 122 / 126 ms** |
| p99 câu tìm khi đang nạp lô | 187 / 142 / 151 ms | **36 / 60 / 70 ms** |
| Nạp, không ai hỏi | 20.908 / 25.850 / 25.157 hàng/giây | **36.431 / 26.747 / 31.721 hàng/giây** |

Tốc độ nạp dao động mạnh giữa các lượt (trung vị tăng ~25%); hai dòng độ trễ lớn nhất thì cả ba cặp cùng chiều. Thời gian
dọn xong không cải thiện ổn định (6,4–13,9 giây so với 6,6–14,9 giây). Đã thử mà không có lợi rõ cho phần SQLite:
`executemany`, trang 16/32/64 KB (commit nhanh hơn nhưng chèn chậm hơn), cache 256 MB (tối đa ~10%). Chạy lại:
`python -X utf8 more.py 600000` trong `H:/SynVec-work/prof`, đặt `SYNBIT_ROOT=H:/SynBit` và `SYNVEC_DIR` là bản cần đo.

**Tách luồng dữ liệu và luồng chỉ mục khi nạp: đã thử, không giữ (16/12/2026).** Ý tưởng: SQLite ghi lô sau trong lúc
lô trước vào chỉ mục. 600.000 × 768, lô 20.000, 3 vòng xen kẽ, trung vị (hàng/giây):

| Kiểu | Trung vị | Từng lượt |
|---|---|---|
| 1 người nạp, như hiện tại | 39.300 | 34.900 / 39.300 / 40.400 |
| 1 người, trả lời ngay sau khi ghi bền, chỉ mục chạy sau | 41.300 (+5%, trong nhiễu) | 41.300 / 41.400 / 38.500 |
| 4 người nạp, như hiện tại | 35.100 | 35.100 / 36.500 / 26.900 |
| 4 người, gối lô, vẫn chờ tới khi tìm thấy | 28.800 (không lợi) | 41.200 / 28.000 / 28.800 |
| Bỏ hẳn phần chỉ mục (trần lợi ích) | 44.900 (+14%) | 37.000 / 44.900 / 46.200 |

Trần chỉ ~14% vì phần lớn thời gian là ghi SQLite; kiểu chạy sau còn làm mất "ghi xong tìm thấy ngay". Muốn nạp nhanh hơn
nhiều thì phải giảm chính phần ghi dữ liệu. Chạy lại: `python -X utf8 lanes.py` trong `H:/SynVec-work/prof`.

**Vector của lô lớn chỉ ghi một lần (áp dụng 17/12/2026).** Trước đây mỗi vector nằm hai chỗ: trong SQLite và trong tệp của
chỉ mục. Nay lô từ 512 hàng và từ 1 MiB ghi vector vào tệp nối đuôi `vectors_<G>.bin` cạnh `data.db`; SQLite chỉ giữ vị
trí (số nguyên `G << 44 | byte`). Đo mã thật so với mã ngay trước đó, 768 chiều, trung vị 3 lượt xen kẽ:

| Mỗi lô | Trước (hàng/giây) | Nay (hàng/giây) | Kho bền (`data.db` + `vectors_*.bin`) |
|---|---|---|---|
| 20.000 hàng (620k hàng) | 36.300 | **65.000** (1,8 lần) | 2,55 → 1,93 GB (−25%) |
| 100 hàng (60k hàng) | 26.800 | 24.200 (trong nhiễu, cùng đường ghi cũ) | không đổi |
| 1 hàng (2k hàng) | 1.160 | 1.130 (như cũ) | không đổi |

Chạy lại: `python -X utf8 once_real.py` trong `H:/SynVec-work/prof` (bản thử trước khi làm: `once.py`).

Những điều phải giữ khi sửa phần này:

- Tệp được fsync xong **trước** COMMIT. Bị ngắt trước COMMIT chỉ để lại byte thừa không ai trỏ tới, nên không cần cắt đuôi.
- Lô nhỏ để nguyên trong SQLite: áp dụng cho mọi lô làm ghi 1 hàng chậm gấp đôi (1.150 → 540, thêm một fsync).
- Byte thừa (lô hỏng, hàng ghi đè hay xoá) được việc nền gom lại khi tệp vượt 1,5 lần dữ liệu sống + 64 MB
  (`Store.reclaim`): chép sang tệp số mới theo từng khúc, xong mới xoá tệp cũ.
- Sao lưu chép cả các tệp vector, tới đúng độ dài lúc chụp SQLite; `data.db` được đặt tên sau cùng.
- Chép sang máy khác không đổi giao thức: `changes()` đọc vector ra rồi mới gửi.
- **Bản SynVec cũ không dùng được kho đã có vector nằm ngoài.** Nếu để nó mở, nó sẽ sao lưu thiếu hết vector mà không báo,
  nên từ lần đầu ghi ra tệp, `meta.dim` mang thêm lời nhắn làm bản cũ từ chối mở. Kho cũ mở bằng bản mới bình thường.

Đã kiểm: `tests/test_vector_files.py` (giết ở từng điểm ghi và điểm gom, sao lưu, bản sao, thiếu tệp, hết đĩa); toàn bộ
bộ kiểm thử chạy lại với mọi lần ghi bị ép qua đường này; `H:/SynVec-work/prof/killvec.py` giết tiến trình 100 lần ở lúc ngẫu
nhiên (5 triệu hàng, 1.163 lần gom), không mất hay sai byte nào. Đây là giết tiến trình; chưa thử rút điện máy thật.

Đã thử mà không lấy: đổi trang SQLite sang 16 KB (không nhanh hơn; kèm tệp nối đuôi thì chậm hơn trang 4 KB).

## 8. So với Milvus, Qdrant, Redis, MongoDB

**Chỉ Redis được đo đối đầu** (`SO_VOI_REDIS.md`). Ba hệ còn lại dưới đây là so tính năng theo tài liệu của họ,
chưa đo tốc độ.

| | SynVec | Milvus | Qdrant | Redis | MongoDB |
|---|---|---|---|---|---|
| Tìm trên card | Có (quét toàn bộ) | Có (đồ thị và quét) | Không, chỉ dựng chỉ mục | chưa tìm hiểu | chưa tìm hiểu |
| Chỉ mục đồ thị cho dữ liệu rất lớn | Có, trên card (gần đúng, chỉ câu không lọc) | Có | Có | Có (đã đo HNSW) | Có |
| Tìm kèm từ khoá | Có (BM25 + trộn hạng, mục 9a) | Có | Có | Có | Có |
| Chia nhiều máy, tự chuyển máy | Không (ngoài phạm vi: SynVec nhắm một máy chủ tại biên) | Có | Có | Có (Redis Cluster) | Có (sharding, replica set) |
| Kiểu dữ liệu kèm theo | **Chỉ cột số nguyên** | Phong phú | Phong phú | Phong phú | Tài liệu đầy đủ |
| Số chiều tối đa | 4096 | lớn hơn | lớn hơn | lớn hơn | 8192 |

Nguồn: [Milvus GPU index](https://milvus.io/docs/gpu-index-overview.md),
[Qdrant GPU indexing](https://qdrant.tech/documentation/tutorials-operations/gpu-accelerated-hnsw-indexing/),
[Qdrant overview](https://qdrant.tech/documentation/concepts/overview/),
[MongoDB vector type](https://www.mongodb.com/docs/search/index/field-types/vector-type/) (xem 14/12/2026).

**Kết luận thẳng: chưa thay thế được cả bốn.** Hợp với: kho tri thức của agent trên một máy, tới vài triệu vector,
tối đa 4096 chiều, cần ghi xong thấy ngay, lọc luôn đúng, nhiều agent hỏi cùng lúc, có tìm kèm từ khoá. Không hợp khi
cần hàng trăm triệu vector hay vector trên 4096 chiều. Chia nhiều máy không nằm trong mục tiêu (nhắm máy chủ tại biên).

## 9a. Tìm từ khoá và tìm lai (không cần mô hình)

Mỗi văn bản ghi kèm vector được đưa vào chỉ mục chữ của SQLite (FTS5) **cùng giao dịch** với dòng dữ liệu nên không lệch
nhau; ghi đè, xoá, bản sao máy khác, sao lưu đều đi theo. Tệp tạo trước khi có tính năng này tự dựng chỉ mục ở lần mở đầu.

```python
col.keyword_search("mùa thu", k=10, flt={"nam": [2010, 2020]}, mode="any")   # "all": phải có đủ mọi từ
col.hybrid_search(vector, "mùa thu", k=10)       # trộn hạng theo vector và theo từ khoá
```

Qua mạng: `POST /v1/collections/<tên>/keywords` với `query`, `k`, `filter`, `mode`, `with_text`; gửi thêm `vector` thì thành
tìm lai (`vector_weight`, `keyword_weight` chỉnh trọng số). Máy chủ có mô hình: `"hybrid": true` tự tạo vector từ chính `query`.
Thư viện: `client.keyword_search(...)`.

- **Từ khoá** là các đoạn chữ ngăn bởi dấu cách; chữ gõ vào luôn được coi là chữ thường, không phải cú pháp tìm kiếm
  (`AND`, `*`, ngoặc kép... không gây lỗi). Điểm là BM25, điểm bằng nhau thì id nhỏ trước. Bỏ dấu và hoa/thường theo Unicode,
  không dùng danh sách từ riêng của ngôn ngữ nào: "HA NOI" khớp "Hà Nội".
- **Bộ lọc cột** áp dụng đúng như khi tìm vector và luôn đủ kết quả nếu còn hàng thoả (lọc mạnh thì hệ thống tự lấy thêm
  ứng viên).
- **Tìm lai** trộn hai bảng xếp hạng bằng RRF: điểm = tổng trọng số / (60 + hạng). Chỉ dùng hạng nên không cần quy đổi điểm cosine
  với điểm BM25. Mỗi bảng lấy tối đa max(4k, 50) hàng. Kết quả kèm `vector_score` và `keyword_score` (rỗng nếu hàng chỉ có ở
  một bảng). Hai lần tìm chạy nối tiếp, không cùng một thời điểm tuyệt đối.
- **Giới hạn đã biết:** (1) chữ viết không có dấu cách (Hán, Nhật, Thái) không tách được từ bên trong, chỉ khớp cả cụm;
  (2) "đ" không được coi là "d" ("duong" không khớp "đường"; "dương" thì khớp "duong"); (3) không tìm theo gốc từ hay đồng nghĩa;
  (4) từ gặp ở gần như mọi hàng chậm (bảng dưới), vì phải chấm điểm mọi hàng khớp; (5) tìm từ khoá chạy trên CPU (SQLite),
  **không** chạy trên card; chỉ phần vector của tìm lai dùng card; (6) bản SQLite không có FTS5 thì báo lỗi rõ khi tìm từ khoá,
  mọi chức năng khác vẫn chạy.
- **Chi phí ghi:** ghi 1 hàng gần như không đổi; nạp hàng loạt có văn bản chậm hơn (bảng dưới) vì phải lập chỉ mục chữ.

Đo (`python bench_keyword.py --root <thư mục tạm>`, số thô `results_keyword.json`; 200.000 hàng, 128 chiều, mỗi văn bản 24 từ
trong bộ 50.000 từ theo phân bố Zipf, hạt giống 2026; RTX 4070 dùng chung; p50 / p95 mili giây):

| Việc | Đo được |
|---|---|
| Nạp (lô 10.000) không văn bản / có văn bản | 59.500 / 16.300 hàng mỗi giây |
| Ghi 1 hàng không văn bản / có văn bản | 1,4 / 1,6 ms |
| Tìm từ khoá hiếm | 0,18 / 0,5 ms |
| Tìm từ khoá hiếm có bộ lọc | 0,15 / 0,3 ms |
| Tìm 1 từ gặp ở phần lớn hàng | 127 / 135 ms |
| Tìm 3 từ phổ biến (any / all) | 180 / 139 ms |
| Tìm lai (vector + 1 từ hiếm) | 2,3 / 3,4 ms |

Kiểm thử: `tests/test_keyword.py` (24 ca: thứ hạng, chế độ any/all, bỏ dấu, ghi đè/xoá, lọc phải đủ k dù đầu bảng bị lọc, cú
pháp lạ, đầu vào sai, id ở biên 64 bit, tệp cũ chưa có chỉ mục, mở lại + ảnh chụp + dọn, thiếu FTS5, ghi đồng thời, qua
mạng, bản sao).

## 9. Tìm theo văn bản

Mô hình tạo vector và mô hình xếp hạng lại chạy ngay trong tiến trình máy chủ, trên cùng card với chỉ mục (dùng
PyTorch). Phần còn lại của SynVec không cần torch.

Cài riêng một môi trường (đã dùng: Python 3.14.5, torch 2.14.1+cu130, transformers 5.27.1, numpy 2.5.4):

```
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\pip install numpy transformers
```

Thêm vào `cfg.json` rồi chạy máy chủ bằng `.venv\Scripts\python`:

```json
"models": {
  "embed":  {"path": "H:/SynVec-models/e5-base", "max_length": 512, "pooling": "mean",
             "query_prefix": "query: ", "passage_prefix": "passage: "},
  "rerank": {"path": "H:/SynVec-models/bge-reranker-v2-m3", "max_length": 512}
}
```

Mô hình đang dùng (đa ngôn ngữ, có tiếng Việt), tải sẵn về máy; SynVec không tự tải qua mạng, chỉ nhận tệp
`safetensors`, không chạy mã đi kèm mô hình:

| Việc | Mô hình | Phiên bản đã tải | Giấy phép |
|---|---|---|---|
| Tạo vector (768 chiều) | [intfloat/multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) | `d128750597153bb5987e10b1c3493a34e5a4502a` | MIT |
| Xếp hạng lại | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` | Apache-2.0 |

Cách dùng:

```python
c.create("tai-lieu")                       # không cần ghi số chiều
c.upsert("tai-lieu", [1, 2], texts=["đoạn văn 1", "đoạn văn 2"])
c.search("tai-lieu", text="câu hỏi", k=5, rerank=True, with_text=True)
```

- **Xếp hạng lại:** lấy `candidates` kết quả gần nhất theo vector (mặc định 50), để mô hình đọc từng cặp câu hỏi –
  đoạn văn rồi giữ `k` cặp điểm cao nhất (`rerank_score`). Hàng không có văn bản mang `rerank_score` rỗng, xếp sau.
- **Một bộ, một mô hình:** bộ sưu tập ghi nhớ dấu của mô hình (băm tệp mô hình + cách gộp + tiền tố + độ dài) ở lô
  văn bản đầu tiên; đổi mô hình thì bị từ chối thay vì trả kết quả vô nghĩa. Bộ đã có vector tự ghi từ ngoài vào
  thì không tìm bằng văn bản được. Ghi bằng vector vào bộ đã gắn mô hình vẫn được: người gọi tự chịu trách nhiệm
  dùng đúng mô hình.
- **Văn bản dài quá `max_length` token** bị cắt: lệnh ghi trả `truncated` là số văn bản bị cắt. Câu hỏi và cặp xếp
  hạng quá dài cũng bị cắt nhưng không được báo. Nên chia tài liệu thành đoạn trước khi ghi.
- Văn bản đọc sau khi tìm nên là bản mới nhất; bị xoá đúng lúc đó thì trả rỗng.
- Bản sao (`follow`) chép cả văn bản; muốn tìm bằng văn bản trên bản sao thì bản sao cũng phải cấu hình cùng mô hình.
- Tệp dữ liệu tạo trước khi có tính năng này được tự thêm cột văn bản lúc mở.

**Phần nào chạy trên CPU:** tách chữ thành token, đọc văn bản từ SQLite, chấm lại bằng số thực, gói trả lời.
Vector câu hỏi có về CPU rồi mới quay lại card để tìm, nên **không phải** "toàn bộ trên card". Đo được: chép kết quả
mô hình về CPU tốn 0,07 ms trong 7 ms của một câu hỏi (khoảng 1%), 4 ms trong 630 ms khi xếp hạng lại, nên bỏ bước
chép này không làm nhanh hơn đáng kể.

### Hai công tắc tốc độ (đều mặc định tắt, vì làm đổi kết quả)

Đặt trong từng mục `embed` / `rerank`:

- `"batch": 8` — gộp nhiều văn bản vào một lượt chạy mô hình. Nhanh hơn nhiều khi đông người hỏi hoặc nạp số lượng
  lớn, nhưng kết quả lệch vài bit cuối so với chạy từng câu (float32: thành phần vector lệch tối đa 0,0000005; điểm
  xếp hạng lại tối đa 0,00002). Mặc định `1`: chạy lại, hay nhiều agent hỏi cùng lúc, đều ra giống hệt từng bit
  (đo trong cùng một máy chủ).
- `"dtype": "float16"` — tính bằng số 16 bit: ít tốn bộ nhớ card hơn và gộp lô hiệu quả hơn, lệch nhiều hơn
  (vector tối đa 0,0007, điểm xếp hạng lại tối đa 0,016). Đổi `dtype` trên bộ đã có dữ liệu **không** bị chặn (vẫn là
  cùng mô hình); muốn giống hệt từng bit thì giữ nguyên một loại.

### Số đo (`bench_models.py`, số thô `results_models.json`, 14/12/2026)

Máy như mục 7. Ngữ liệu: 138–146 đoạn văn tiếng Việt từ các tệp `.md` của SynVec, 16 agent, xếp hạng lại 50 đoạn,
`max_length` 512. Khoảng số là của ba lượt đo trên máy dùng chung card (máy bận hơn thì chậm tới gần 2 lần); tệp
số thô giữ lượt cuối.

| Việc | float32 | float16 |
|---|---|---|
| Một câu hỏi, không xếp hạng lại (thời gian giữa) | 7–13 ms | 7,5–13 ms |
| Một câu hỏi, có xếp hạng lại 50 đoạn | 0,63–1,02 giây | 0,52–0,97 giây |
| Nạp văn bản, đoạn/giây: `batch` 1 → 32 | 89–160 → 472–494 | 90–161 → 1240–1400 |
| 16 agent, không xếp hạng lại, câu/giây: `batch` 1 → 8 | 82–120 → 352–650 | 66–130 → 328–676 |
| 16 agent, có xếp hạng lại, câu/giây: `batch` 1 → 8 | 0,9–1,4 → 2,3 | 0,9–1,8 → 5,2–6,0 |
| Bộ nhớ card cao nhất cho hai mô hình | 4,1–4,3 GB | 2,1 GB |

`batch` 32 không nhanh hơn 8 đáng kể khi hỏi đồng thời (đoạn ngắn phải đệm cho bằng đoạn dài nhất).

Một câu hỏi không xếp hạng lại gồm: tách token 0,2 ms, mô hình 6,3 ms, chép về 0,07 ms, tìm vector 1,7 ms, đọc văn
bản 0,2 ms.

**Chỗ chậm nhất là xếp hạng lại:** mỗi cặp câu hỏi – đoạn văn là một lượt mô hình lớn (khoảng 12–20 ms), nên 16 agent
cùng bật thì mỗi người chờ khoảng 7–17 giây (float32). Cần nhanh thì giảm `candidates`, hoặc bật `float16` cùng
`batch` 8 (bảng thời gian theo số đoạn ở dưới), hoặc chỉ xếp hạng lại cho câu khó.

### Độ đúng trên tiếng Việt (`eval_vi.py`, số thô `results_eval_vi.json`, 14/12/2026)

Hai bộ có sẵn đáp án, mỗi câu hỏi có một đoạn đúng được đánh dấu:

| Bộ | Kho | Câu hỏi | Kiểu văn bản |
|---|---|---|---|
| [UIT-ViQuAD 2.0](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0) `406f09a4` | 5.317 đoạn (43 đoạn bị cắt ở 512 token) | 1.000 câu tập kiểm định | Hỏi đáp trên Wikipedia |
| [Zalo AI Legal](https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn) `12d76d4d` | 61.425 điều luật (10.870 điều bị cắt) | 788 câu | Tra cứu pháp luật |

Tỉ lệ câu hỏi có đoạn đúng nằm đầu / trong 5 / trong 10 kết quả (%):

| Cách tìm | ViQuAD đầu | 5 | 10 | Zalo đầu | 5 | 10 |
|---|---|---|---|---|---|---|
| Chỉ theo vector | 64,6 | 86,0 | 91,0 | 43,4 | 68,9 | 77,2 |
| Xếp hạng lại 10 đoạn | 82,1 | 90,6 | 91,0 | 56,5 | 75,3 | 77,2 |
| Xếp hạng lại 20 đoạn | 82,9 | 92,2 | 93,1 | 58,9 | 80,3 | 84,7 |
| **Xếp hạng lại 50 đoạn (mặc định)** | 85,3 | 95,1 | 96,4 | 60,2 | 84,6 | 90,2 |
| Xếp hạng lại 100 đoạn | 86,1 | 96,1 | 97,2 | 60,4 | 84,2 | 90,6 |

- **Nên bật xếp hạng lại:** đoạn đúng đứng đầu tăng 17–22 điểm (ViQuAD) và 13–17 điểm (Zalo); sai số 95% khoảng ±3 điểm.
- **50 đoạn là đủ.** 100 đoạn tốn gấp đôi thời gian mà hơn không đáng kể. Cần nhanh hơn thì dùng 20.
- `float16` cho độ đúng **giống float32 tới 4 chữ số** ở mọi ô trên.
- Chỉ mục nén trả cùng độ đúng với tính chính xác bằng số thực (trùng 99,98–100% trong 100 kết quả đầu).
- Đối chiếu: dựng ViQuAD đúng như MTEB thì được nDCG@10 0,5765, khớp số công bố 0,57648 của cùng mô hình
  ([kết quả MTEB](https://github.com/embeddings-benchmark/results/tree/main/results/intfloat__multilingual-e5-base)),
  nên cách tạo vector (tiền tố, cách gộp) là đúng.
- Giới hạn: câu hỏi ViQuAD được viết khi đang nhìn đoạn văn nên dễ hơn thực tế; bộ Zalo chỉ tính điều luật được đánh
  dấu; 1.433 điều trong kho Zalo trùng chữ nhau. Chưa thử chia điều luật dài thành đoạn nhỏ.

Thời gian chờ một câu hỏi có xếp hạng lại (ms, giữa của 30 câu, hai lượt; `eval_vi.py --speed`, số thô
`results_eval_vi_speed.json`; khoảng là từ hai bộ):

| Số đoạn xếp lại | float32, `batch` 1 (mặc định) | float32, `batch` 8 | float16, `batch` 1 | float16, `batch` 8 |
|---|---|---|---|---|
| 10 | 240–260 | 160–290 | 220–250 | **74–100** |
| 20 | 460–520 | 300–440 | 470–500 | **110–160** |
| 50 | 1.170–1.940 | 680–1.070 | 1.120–1.210 | **250–350** |
| 100 | 2.310–2.670 | 1.330–2.070 | 2.030–2.320 | **450–640** |

Cần nhanh thì bật **cả** `float16` và `batch` 8 cho `rerank`: chỉ bật `float16` không nhanh hơn. Mặc định vẫn giữ
`float32`, `batch` 1 vì hai công tắc này làm lệch bit cuối.

Chạy lại (cần thêm `pip install pyarrow`; tải hai bộ dữ liệu về `<dữ liệu>\zalo-legal` và `<dữ liệu>\viquad`):

```
.venv\Scripts\python -I -X utf8 eval_vi.py <thư mục mô hình> <dữ liệu>
.venv\Scripts\python -I -X utf8 eval_vi.py <thư mục mô hình> <dữ liệu> --speed
```

Trên Windows, bộ nhớ của tiến trình tính cả phần giữ trên card: hai mô hình float32 đã hơn 6 GB, lô 32 đẩy quá
12 GB; lô 8 giữ đỉnh khoảng 9 GB.


## 8. Nút thắt của một lượt tìm trên card (đo 17/12/2026)

Máy RTX 4070, 1 triệu × 768, seed cố định; công cụ `H:/SynVec-work/prof/phase.py`, `split.py`, `hostprof.py`.

| Lượt | Cả lượt trong khoá card | Riêng chấm điểm | Cả đường `search`/`search_many`, không cache |
|---|---|---|---|
| 1 câu | 2,5 ms | 1,8 | 4,1–4,4 |
| 8 câu | 3,1 | 2,1 | 6,2–6,6 |
| 16 câu | 3,3–3,4 | 2,0 | 8,0–8,8 |

- Chi phí cố định của begin+finish rỗng chỉ 0,045 ms: card chỉ chờ một lần cho cả lượt, nên **gộp nhân/đồ thị lệnh chỉ tiết kiệm tối đa khoảng 1 ms** trong ~3,3 ms phần card (gmax 0,1–0,5 ms, select 0,6, chấm lại 0,15–0,43 ms, đo riêng có kèm đồng bộ).
- Quét 768 MB trong ~1,7 ms ≈ 450 GB/s, sát trần băng thông của 4070: muốn quét nhanh hơn phải đọc ít byte hơn, không phải xếp lệnh khéo hơn.
- ~60% thời gian của lượt 16 câu (~5 ms) là xử lý Python trên máy (`_finish`, `_merge`, `_settle`, `fetch`, lượng tử hoá), và khoá card bận ~92% khi 32 luồng. Đã làm: `cache.py` thay `copy.deepcopy` bằng `_clone` (~3 lần nhanh hơn), `_merge` bỏ nối mảng khi chỉ một đoạn; mỗi thay đổi chỉ cho 0–5% cả đường (trong nhiễu), 294 bài kiểm qua.
- Đính chính: nhận định ban đầu "nhiều lần chờ card / nhiều nhân" là sai theo số đo trên.

**Giảm xử lý trên máy (17/12/2026, kết quả giữ nguyên).** `_merge` chỉ xếp 2c hàng đầu (argpartition trên một khoá int64 `~điểm, id`), không xếp cả ~800 ứng viên; cần nới quá thì gộp lại: 93 → 28 µs mỗi lần gộp. Kèm `_clone` thay `deepcopy` trong đệm. Đo A/B xen kẽ 5 cặp, mỗi lượt một tiến trình mới (`H:/SynVec-work/prof/ab.py`, 1M×768, không trúng đệm), trung vị: lượt 16 câu 8,87 → 7,76 ms (−12%), 32 luồng gọi lẻ 1.556 → 1.751–1.807 câu/s (trung vị 1.768, +13%), lượt 1 câu không đổi (3,87 → 3,81). Bẫy: khi có chương trình điểm, cột "điểm" là float đổi bit thành int32 trải hết miền, nên khoá phải dùng `~điểm` (không phải `max − điểm`, sẽ tràn); đã so ngẫu nhiên 20.000 ca với lexsort, 294 bài kiểm qua.
