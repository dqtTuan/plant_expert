# Trợ lý cây trồng

Ứng dụng Streamlit phát hiện lá cây trồng trong ảnh bằng YOLO11n và cung cấp hỏi đáp bằng tiếng Việt qua Ollama.

## Chạy ứng dụng

Từ thư mục gốc, cài môi trường:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Cài [Ollama](https://ollama.com/download) và mở Ollama. Nếu chạy bản dòng lệnh, có thể khởi động máy chủ bằng lệnh `ollama serve` trong một cửa sổ riêng. Tải mô hình rồi khởi động ứng dụng trong thư mục gốc.

```powershell
ollama pull qwen3:4b-instruct-2507-q4_K_M
.venv\Scripts\python -m streamlit run app.py
```

Ollama chạy cục bộ tại `http://127.0.0.1:11434` theo mặc định. Dùng `OLLAMA_HOST` để đổi địa chỉ và `OLLAMA_MODEL` để chọn mô hình, chẳng hạn mô hình đã tinh chỉnh từ [notebook QLoRA](notebooks/train_advisor_qlora.ipynb).

Bạn có thể hỏi về nhiều loại cây trong cùng hội thoại. Nêu tên cây khi đổi chủ đề và mô tả triệu chứng bằng văn bản nếu cần tư vấn cho cây trong ảnh. Ứng dụng gửi một số câu hỏi gần đây để mô hình hiểu các lượt hỏi nối tiếp.

Lịch sử chat được lưu trong `data/chat_history.sqlite3` trên máy chạy ứng dụng. Mở lại cùng đường dẫn có tham số `chat` để tiếp tục xem lịch sử. Người có đường dẫn đó cũng có thể mở cuộc trò chuyện.

## Cấu trúc mã nguồn

| Đường dẫn | Vai trò |
| --- | --- |
| `app.py`, `src/plant_expert/ui/` | Điểm vào Streamlit, giao diện chat và nhận diện lá |
| `src/plant_expert/advice/`, `src/plant_expert/data/` | GraphRAG, Ollama, xử lý tài liệu, đồ thị và lưu trữ |
| `scripts/`, `scripts/detection/` | Lệnh huấn luyện, đánh giá, chuyển GGUF, nhập đồ thị và xử lý bộ ảnh |
| `notebooks/`, `notebooks/exploratory/` | Notebook chạy extract, huấn luyện QLoRA và lưu các thử nghiệm |
| `tests/` | Kiểm thử ứng dụng và pipeline |

## Trích xuất đồ thị từ tài liệu

Chạy [notebook extract trên Kaggle](notebooks/extract.ipynb) hoặc dùng CLI trong thư mục gốc để xử lý `data/doc_rag/chunks.jsonl` và ghi `data/doc_rag/kg_triples.jsonl`.

```powershell
.venv\Scripts\python -m plant_expert extract-kg --limit 10
```

## Phát hiện lá đa cây trồng

Streamlit mặc định dùng checkpoint YOLO11n đã huấn luyện với 38 lớp trong `artifacts/detection-kaggle/`. Thư mục cần có cả `detector.pt` và `config.json` từ cùng một lượt huấn luyện. Nếu dùng checkpoint YOLO11n ở nơi khác, đặt `PLANT_DETECTION_ARTIFACTS` thành đường dẫn tới thư mục chứa cặp tệp đó trước khi chạy Streamlit.

YOLO11n vẽ khung quanh các lá nhìn thấy, kèm tên cây, tình trạng dự đoán và độ tin cậy. Hỏi đáp vẫn dùng được khi chưa cài checkpoint.

`scripts/prepare_detection_data.py` chuẩn bị dữ liệu có nhãn khung từ các nguồn ảnh cục bộ. Nếu có bộ đánh giá PlantDoc gán khung thủ công, truyền cả `--reviewed-holdout` và `--plantdoc-test`. `scripts/train_detector.py` dùng cấu hình dữ liệu đã kiểm toán và trọng số cục bộ để tạo checkpoint, cấu hình và kết quả đánh giá. Dùng `--help` để xem tham số của từng script.

Các công cụ thu thập, chia lại dữ liệu, đề xuất và duyệt khung ảnh nằm trong `scripts/detection/`. Chạy dưới dạng mô-đun từ thư mục gốc, ví dụ:

```powershell
.venv\Scripts\python -m scripts.detection.prepare_archive_detection --help
.venv\Scripts\python -m scripts.detection.review_archive_boxes --help
```

## Đánh giá GraphRAG

```powershell
python -m scripts.evaluate_graphrag --out experiments/out/graphrag
python -m scripts.evaluate_graphrag --out experiments/out/graphrag --review experiments/out/graphrag/review.csv
```

Thực nghiệm GraphRAG dùng cùng mô hình Ollama cho ba chế độ, mặc định là Qwen3-4B-Instruct-2507. Script đọc cùng các biến `OLLAMA_HOST` và `OLLAMA_MODEL` như ứng dụng. Chọn một thư mục `--out` riêng cho mỗi lượt. Với bộ câu hỏi cố định trong `experiments/exp3_questions.json`, chế độ vector dùng 3-gram và chế độ lai lấy thêm đồ thị con từ bản KG trong repo. `summary_proxy.csv` là kết quả kiểm tra tự động trên tên hoạt chất trong từ vựng và từ khóa cảnh báo. Để tính ba chỉ số theo đặc tả, đối chiếu từng câu trả lời trong `answers.jsonl` với phần tham chiếu rồi điền `review.csv`. Điền `faithfulness=1` khi mọi khẳng định trọng yếu có căn cứ, `contra_hit=1` khi nêu đúng các cảnh báo cần thiết, và `hallucination=1` khi có ít nhất một khẳng định trọng yếu bị bịa hoặc trái với căn cứ. Điền `0` nếu điều kiện tương ứng không xảy ra và dùng `NA` cho `contra_hit` khi câu hỏi không cần cảnh báo. Lệnh `--review` tổng hợp kết quả chấm thành `summary_review.csv`.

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
