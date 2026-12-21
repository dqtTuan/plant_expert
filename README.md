# Chẩn đoán bệnh cà chua từ ảnh

1. **CNN + MC Dropout (T=20).** ConvNeXt-Tiny chạy 20 lượt suy luận có Dropout. Ứng dụng lấy trung bình xác suất lớp, tính entropy dự đoán và mutual information (MI).
2. **Active Bayesian Questioning.** Khi entropy vượt ngưỡng trong checkpoint, hệ thống hỏi tối đa ba câu triệu chứng. Mỗi lượt chọn câu có Information Gain cao nhất và cập nhật hậu nghiệm Bayes theo câu trả lời.
3. **Agricultural GraphRAG.** Với bệnh ứng viên, ứng dụng lấy đồ thị con hai bước và tìm đoạn cẩm nang liên quan bằng vector. Gemini 3.5 Flash-Lite nhận câu hỏi và dữ liệu truy xuất dưới dạng văn bản để tổng hợp câu trả lời. Nếu Gemini không khả dụng, ứng dụng hiển thị dữ liệu truy xuất trực tiếp.

## Chạy ứng dụng

Từ thư mục gốc, cài môi trường:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Ứng dụng đọc `model.pt` và `config.json` trong `artifacts/` mặc định. Để dùng mô hình từ pipeline bên dưới, đặt `$env:PLANT_ARTIFACTS = 'artifacts/training'`. Nếu chỉ cần thử luồng với ảnh mẫu, tạo checkpoint chưa huấn luyện bằng lệnh dưới đây. Script bảo vệ checkpoint có sẵn khỏi bị ghi đè.

```powershell
.venv\Scripts\python scripts/bootstrap_demo.py
```

Nếu muốn dùng embeddings BGE-M3 để tìm đoạn cẩm nang, chạy Ollama rồi tạo chỉ mục. Ứng dụng có thể truy xuất bằng vector 3-gram khi không có Ollama.

```powershell
ollama pull bge-m3
.venv\Scripts\python scripts/build_index.py
```

Tạo API key trong [Google AI Studio](https://aistudio.google.com/api-keys), rồi đặt biến môi trường trong cùng cửa sổ PowerShell dùng để khởi động ứng dụng. Nhập câu hỏi trong khung chat. Để hỏi về một lá cà chua cụ thể, tải ảnh và hoàn tất chẩn đoán ở thanh bên trước khi gửi tin nhắn.

```powershell
$env:GEMINI_API_KEY = "<API key của bạn>"
.venv\Scripts\python -m streamlit run app.py
```

Lịch sử chat được lưu trong `data/chat_history.sqlite3` trên máy chạy ứng dụng. Mở lại cùng đường dẫn có tham số `chat` để tiếp tục xem lịch sử. Người có đường dẫn đó cũng có thể mở cuộc trò chuyện.

## Cấu trúc mã nguồn

- `app.py` khởi động Streamlit và ghép thanh bên chẩn đoán với khung chat.
- `src/plant_expert/training/` đọc và chia dữ liệu, huấn luyện, đánh giá và xuất checkpoint.
- `src/plant_expert/diagnosis/` chứa mô hình, tiền xử lý ảnh, suy luận MC Dropout và hỏi đáp triệu chứng Bayes. Huấn luyện và suy luận dùng chung mã mô hình.
- `src/plant_expert/advice/` định tuyến câu hỏi, truy xuất dữ kiện, gọi API mô hình và tổng hợp tư vấn. Các prompt nằm ở `advice/prompts.py`.
- `src/plant_expert/data/` quản lý đồ thị tri thức, kết nối Neo4j và lịch sử chat trong SQLite.
- `src/plant_expert/ui/` hiển thị khung chat và thanh bên chẩn đoán.
- `notebooks/` chứa notebook đã đăng ký trong pipeline. `notebooks/exploratory/` dành cho notebook khám phá. `tests/` kiểm thử thư viện và ứng dụng.

## Tái lập pipeline ML

Dùng Python 3.12 và chạy từ thư mục gốc. `requirements-ml.txt` ghim phiên bản các thư viện chính của pipeline. Kích hoạt môi trường trước khi chạy DVC để các stage và kernel dùng cùng Python.

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-ml.txt
python -m ipykernel install --sys-prefix --name plant-expert
dvc repro
dvc metrics show
```

1. `prepare_data` lấy hai revision đã ghim của PlantVillage và PlantDoc. DVC theo dõi ảnh trong `data/raw`, kèm mã băm trong `dvc.lock` sau khi stage chạy. Dữ liệu chat và dữ liệu tri thức của ứng dụng có đường dẫn riêng.
2. `train` chạy `notebooks/train_uncertainty.ipynb` qua Papermill. DVC theo dõi notebook đã thực thi ở `experiments/out/train_uncertainty.ipynb` và checkpoint ở `artifacts/training/`. Dùng `params.yaml` để thay đổi seed, thiết bị hoặc bật `smoke` cho một vòng chạy ngắn.
3. `experiments/metrics.json` ghi accuracy, coverage và selective risk. Với PR ảnh hưởng tới ML, chạy `dvc metrics diff <nhánh-gốc>` và đưa kết quả vào mẫu PR. Commit `dvc.lock` và file chỉ số thật từ lần chạy. Mỗi nhánh cần có chỉ số để so sánh.

Lần chạy đầu cần mạng để lấy dữ liệu và trọng số khởi tạo. Nếu nhóm có DVC remote chung, cấu hình remote rồi dùng `dvc push` để chia sẻ cache và `dvc pull` để khôi phục. Mặc định pipeline dùng CPU, seed và số luồng cố định. So sánh độ tái lập trên cùng phiên bản thư viện và phần cứng. Notebook đã chạy có metadata thời gian nên có thể khác ở mức tệp dù chỉ số giống nhau.

## Kiểm thử

```powershell
.venv\Scripts\python -m pytest -q
```

## Nhập đồ thị vào Neo4j

Kiểm tra kết nối AuraDB trước khi nhập dữ liệu:

```powershell
.venv\Scripts\python -m pip install neo4j
.venv\Scripts\python neo4j_connection.py
```

File mặc định kết nối `neo4j+s://801041a7.databases.neo4j.io`, user `801041a7` và database `801041a7`. Đặt mật khẩu qua biến môi trường `NEO4J_PASSWORD`. Có thể đặt `NEO4J_URI`, `NEO4J_USERNAME` (hoặc `NEO4J_USER`) và `NEO4J_DATABASE` để đổi cấu hình. Thông báo thành công là `connection_ok = 1`. Trong mã Python, dùng `from plant_expert.data.neo4j_connection import connect_neo4j` và `with connect_neo4j() as driver:` để mở và đóng kết nối.

Bật Neo4j 5 trở lên và chạy các lệnh sau. Script dùng cấu hình kết nối trong `src/plant_expert/data/neo4j_connection.py` và cập nhật dữ liệu từ `kg/kg.json`.

```powershell
.venv\Scripts\python -m pip install neo4j
.venv\Scripts\python scripts/import_neo4j.py
```

Mặc định script dùng AuraDB đã cấu hình ở trên, tài khoản `801041a7` và database `801041a7`. Dùng `--uri`, `--user` và `--database` nếu dùng cấu hình khác. Biến môi trường `NEO4J_PASSWORD` được ưu tiên hơn mật khẩu trong file; `NEO4J_USERNAME` hoặc `NEO4J_USER` dùng để đổi tài khoản. Tài khoản cần quyền ghi dữ liệu và tạo ràng buộc duy nhất cho `PlantKG.uid`. Chạy lại cùng dữ liệu sẽ cập nhật theo ID và không tạo bản sao.

Để xem đồ thị con của bệnh mốc sương trong Neo4j Browser:

```cypher
MATCH path = (:PlantKG:Disease {uid: 'disease:Late_blight'})-[*1..2]->()
RETURN path
LIMIT 30
```


## GraphRAG truy xuất từ AuraDB

Ứng dụng Streamlit đọc đồ thị con hai bước trực tiếp từ Neo4j khi câu hỏi cần dữ liệu chẩn đoán. Dữ liệu AuraDB cần được nhập bằng `scripts/import_neo4j.py` trước. Nếu dữ liệu đã có thì không cần nhập lại. Thuộc tính hoạt chất, liều lượng, thời gian cách ly, nguồn và cảnh báo được lấy từ database. Nếu kết nối lỗi hoặc chưa có bệnh cần tìm, ứng dụng báo lỗi thay vì tự dùng đồ thị JSON thay thế.

`kg/kg.json` vẫn cung cấp danh sách bệnh và xác suất triệu chứng cho phần hỏi đáp Bayes; cẩm nang và chỉ mục vector vẫn nằm cục bộ. Khi thêm hoặc đổi ID bệnh, cần đồng bộ file này, checkpoint và dữ liệu Neo4j.

```powershell
.venv\Scripts\python -m streamlit run app.py
```
