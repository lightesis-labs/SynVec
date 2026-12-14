# CSDL vector SynVec (gói `synvec/`)

Một CSDL lưu vector và tìm các vector gần nhất. Dữ liệu lưu bền bằng SQLite trên đĩa; phần tìm kiếm chạy trên
card NVIDIA (dùng nhân của SynBit), không có card thì chạy trên CPU với **kết quả giống hệt**.
Máy nào đã được kiểm chứng: [HO_TRO_PHAN_CUNG.md](HO_TRO_PHAN_CUNG.md).

Một máy, một tiến trình máy chủ cho mỗi thư mục dữ liệu. Chạy trên Windows; đường Linux (khoá thư mục bằng
`fcntl`) có viết nhưng **chưa thử**.

## 1. Chạy

Cần Python, NumPy và thư mục `H:\SynBit` (đổi bằng biến `SYNBIT_ROOT`). Muốn tìm theo văn bản thì cần thêm
torch và transformers (mục 9).

```
cd H:\SynVec
python -m synvec newkey --config cfg.json --tenant demo --role admin    # in khoá một lần, cấu hình chỉ lưu bản băm
python -m synvec serve  --config cfg.json
```

Tệp `cfg.json` mẫu:

```json
{ "root": "D:/synvec-data", "host": "127.0.0.1", "port": 7700, "gpu": 0,
  "backup_dir": "D:/synvec-backup", "max_batch": 8, "tenants": {} }
```

`newkey` cần tệp đã có sẵn và tự thêm khoá vào `tenants`. Các mục khác xem đầu tệp `synvec/server.py`
(`gpu_budget_mb`, `segment_rows`, `snapshot_every_s`, `compact_ratio`, `keep_warm_ms`, `max_body_mb`, `socket_timeout_s`, `follow`).
`"gpu": null` là chạy CPU. Máy chủ không tự mã hoá đường truyền: khi mở ra ngoài máy phải đặt sau một cổng HTTPS.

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
| Tìm | Top k (tối đa 1000), lọc theo khoảng trên các cột số nguyên (nhiều cột cùng lúc). |
| Văn bản | Lưu kèm mỗi vector và trả lại khi tìm; có mô hình thì ghi, tìm, xếp hạng lại thẳng bằng văn bản (mục 9). |
| Nhiều dự án | Mỗi khoá thuộc một dự án, chỉ thấy bộ sưu tập của dự án đó. |
| Quyền | `read` tìm; `write` thêm ghi/xoá; `admin` thêm tạo/xoá bộ, ảnh chụp, dọn, sao lưu; `replicate` cho máy bản sao. |
| Dữ liệu lớn hơn bộ nhớ card | Phần vượt hạn mức được chép lên card theo từng câu hỏi (chậm hơn, cùng kết quả). |
| Sao lưu | Lúc máy chủ đang chạy: `POST /v1/collections/<tên>/backup`; lúc tắt: lệnh `backup` / `restore`. |
| Bản sao máy khác | Mục `follow` trong cấu hình: chép thay đổi theo số thứ tự; bản sao chỉ đọc. |
| Dọn hàng đã xoá | Tự làm khi hàng chết quá 30% (`compact_ratio`), vẫn phục vụ trong lúc dọn. |

## 3. Cơ chế (ngắn gọn)

- **Nguồn sự thật** là `data.db` (SQLite). Chỉ mục 8 bit và `snapshot.bin` chỉ là bản dựng lại được.
- **Mở lại sau khi bị tắt đột ngột:** đọc ảnh chụp (có kiểm CRC32) rồi áp các thay đổi mới hơn từ SQLite. Ảnh
  chụp hỏng hoặc không khớp thì dựng lại từ đầu.
- **Tìm:** chấm nhanh bằng điểm 8 bit để lấy ứng viên, rồi chấm lại bằng số thực 32 bit. Nếu kết quả cuối nằm
  sát đáy danh sách ứng viên thì tự lấy thêm. Đây là tìm **gần đúng rất cao**, không phải chính xác tuyệt đối.
- **Gộp câu hỏi (cho nhiều agent):** các câu đến cùng lúc được trả lời chung một lượt quét (tối đa `max_batch` = 8).
  Không chờ cho đủ lô: chỉ có một người hỏi thì chạy ngay. Mỗi câu vẫn có bộ lọc và k riêng; kết quả giống hệt
  lúc hỏi từng câu. Đổi lại, card giữ thêm 4 byte cho mỗi hàng và mỗi câu trong lượt (1 triệu hàng, 8 câu: 32 MB).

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
- Tối đa 1024 chiều. Độ giống: tích vô hướng, hoặc cosine khi `normalize=true` (không có khoảng cách Euclid).
- Mỗi vector kèm được một đoạn văn bản (không kèm JSON); không tìm theo từ khoá.
- Thang nén 8 bit chốt ở lô ghi đầu tiên (hoặc đặt `scale` khi tạo). Lô đầu quá ít hoặc không tiêu biểu thì nên đặt tay.
- Dùng trong cùng một tiến trình Python: nếu nhiều luồng hỏi dồn dập không nghỉ một bộ **đang rỗng**, việc ghi chậm hẳn
  (đo: ghi 100 hàng mất 10 giây với 12 luồng, có card; CPU 1,6 giây) vì câu hỏi trả về tức thì nên các luồng giành nhau
  khoá chung của Python. Bộ đã có dữ liệu thì không bị (ghi 1000 hàng 0,03 giây), nghỉ 1 ms giữa hai câu cũng hết.
  Chưa đo qua cổng mạng.
- Không chia dữ liệu ra nhiều máy, không tự chuyển sang máy dự phòng khi máy chính hỏng.
- Tìm bằng cách quét mọi hàng (không có chỉ mục kiểu đồ thị HNSW): thời gian tăng theo số hàng.

## 6. Kiểm thử

```
cd H:\SynVec
python -m unittest discover -s tests                    # có card
$env:SYNVEC_TEST_GPU="none"; python -m unittest discover -s tests   # chỉ CPU
```

70 kiểm thử (14/12/2026). Python thường: đạt cả hai chế độ, bỏ qua các mục mô hình thật (có card bỏ qua 5, chỉ CPU
bỏ qua 7). Chạy đủ cả mô hình thật thì dùng môi trường ở mục 9 và đặt biến `SYNVEC_MODELS` trỏ tới thư mục chứa hai
mô hình: đạt 70/70. `tests/reference.py` là cách tính độc lập, chậm mà rõ, để đối chiếu. `tests/test_faults.py` giữ lại các lỗi mà phiên kiểm tra độc lập đã tìm ra:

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
| Bên gọi khai thân dài mà không gửi | Kết nối treo mãi (nay trả 408 sau `socket_timeout_s`) |
| `refine` là chuỗi `"false"`, `search` nhận nhiều vector | Hiểu thành bật; lặng lẽ bỏ các câu sau |

## 7. Số đo

Máy: RTX 4070 12 GB (driver 610.88, dùng chung với ứng dụng khác), Windows 11, Python 3.14.5. Dữ liệu: 1 triệu
vector Cohere × 768 chiều, top 10.

### Nhiều agent hỏi cùng lúc (`python bench_agents.py --root <thư mục tạm>`, số thô `results_db_agents.json`)

Mỗi agent hỏi liên tục, trộn 9 kiểu lọc. "Có ghi" = đồng thời ghi rồi xoá ~930 hàng/giây. 0 câu trả lời sai so với
lúc hỏi một mình. Đơn vị câu/giây (trong ngoặc: thời gian chờ giữa, ms).

| Agent | Thư viện: từng câu → gộp | Qua mạng: từng câu → gộp | Qua mạng, có ghi: từng câu → gộp |
|---|---|---|---|
| 1 | 248 → 224 | 202 → 206 | 145 → 184 |
| 4 | 251 → 347 | 235 → 346 | 185 → 277 |
| 8 | 243 → 406 | 232 → 413 | 192 → 334 |
| 16 | 235 → **510** (67 → 31) | 191 → **511** (80 → 30) | 178 → **377** (89 → 41) |

Gộp câu cho khoảng **2–2,7 lần** nhiều câu hơn khi 16 agent cùng hỏi. Một agent thì không đổi (chênh lệch ở dòng
1 là nhiễu đo). Mỗi ô là một lượt 5 giây trên máy dùng chung, nên coi sai số khoảng ±15%.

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

## 8. So với Milvus, Qdrant, Redis, MongoDB

**Chỉ Redis được đo đối đầu** (`SO_VOI_REDIS.md`). Ba hệ còn lại dưới đây là so tính năng theo tài liệu của họ,
chưa đo tốc độ.

| | SynVec | Milvus | Qdrant | Redis | MongoDB |
|---|---|---|---|---|---|
| Tìm trên card | Có (quét toàn bộ) | Có (đồ thị và quét) | Không, chỉ dựng chỉ mục | chưa tìm hiểu | chưa tìm hiểu |
| Chỉ mục đồ thị cho dữ liệu rất lớn | **Không** | Có | Có | Có (đã đo HNSW) | Có |
| Chia nhiều máy, tự chuyển máy | **Không** | Có | Có | Có (Redis Cluster) | Có (sharding, replica set) |
| Kiểu dữ liệu kèm theo | **Chỉ cột số nguyên** | Phong phú | Phong phú | Phong phú | Tài liệu đầy đủ |
| Số chiều tối đa | **1024** | lớn hơn | lớn hơn | lớn hơn | 8192 |

Nguồn: [Milvus GPU index](https://milvus.io/docs/gpu-index-overview.md),
[Qdrant GPU indexing](https://qdrant.tech/documentation/tutorials-operations/gpu-accelerated-hnsw-indexing/),
[Qdrant overview](https://qdrant.tech/documentation/concepts/overview/),
[MongoDB vector type](https://www.mongodb.com/docs/search/index/field-types/vector-type/) (xem 14/12/2026).

**Kết luận thẳng: chưa thay thế được cả bốn.** Hợp với: kho tri thức của agent trên một máy, tới vài triệu vector,
tối đa 1024 chiều, cần ghi xong thấy ngay, lọc luôn đúng, nhiều agent hỏi cùng lúc. Không hợp khi cần nhiều máy,
hàng trăm triệu vector, vector trên 1024 chiều (nhiều mô hình nhúng phổ biến dùng 1536 hoặc 3072), hay tìm kèm
từ khoá.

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

