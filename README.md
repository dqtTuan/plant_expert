# Chẩn đoán bệnh cà chua từ ảnh

1. **CNN + MC Dropout (T=20).** ConvNeXt-Tiny chạy 20 lượt suy luận có Dropout. Ứng dụng lấy trung bình xác suất lớp, tính entropy dự đoán và mutual information (MI).
2. **Active Bayesian Questioning.** Khi entropy vượt ngưỡng trong checkpoint, hệ thống hỏi tối đa ba câu triệu chứng. Mỗi lượt chọn câu có Information Gain cao nhất và cập nhật hậu nghiệm Bayes theo câu trả lời.
3. **Agricultural GraphRAG.** Với bệnh ứng viên, ứng dụng lấy đồ thị con hai bước và tìm đoạn cẩm nang liên quan bằng vector. Ollama tổng hợp câu trả lời từ hai nguồn. Khi Ollama không khả dụng, ứng dụng vẫn truy xuất bằng vector 3-gram và hiển thị căn cứ trực tiếp.

## Chạy ứng dụng

Từ thư mục gốc, cài môi trường:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Chạy [notebook huấn luyện](notebooks/train_uncertainty.ipynb) trên Colab, Kaggle hoặc máy cục bộ. Giải nén `artifacts.zip` để có `artifacts/model.pt` và `artifacts/config.json`. Nếu chỉ cần thử luồng với ảnh mẫu, tạo checkpoint chưa huấn luyện bằng lệnh dưới đây. Script bảo vệ checkpoint có sẵn khỏi bị ghi đè.

```powershell
.venv\Scripts\python scripts/bootstrap_demo.py
```

Để dùng embeddings BGE-M3 và phần tổng hợp của Ollama, chạy Ollama rồi tạo chỉ mục:

```powershell
ollama pull bge-m3
ollama pull qwen2.5:7b-instruct
.venv\Scripts\python scripts/build_index.py
```

Khởi động ứng dụng và tải ảnh lá hoặc chọn ảnh mẫu:

```powershell
.venv\Scripts\python -m streamlit run app.py
```

## Kiểm thử

```powershell
.venv\Scripts\python -m pytest -q
```

## Nhập đồ thị vào Neo4j

Bật Neo4j 5 trở lên và chạy các lệnh sau. Script sẽ hỏi mật khẩu và cập nhật dữ liệu từ `kg/kg.json`.

```powershell
.venv\Scripts\python -m pip install neo4j
.venv\Scripts\python scripts/import_neo4j.py
```

Mặc định script dùng `bolt://localhost:7687`, tài khoản `neo4j` và database `neo4j`. Dùng `--uri`, `--user` và `--database` nếu dùng cấu hình khác. Có thể đặt `NEO4J_PASSWORD` để chạy tự động. Tài khoản cần quyền ghi dữ liệu và tạo ràng buộc duy nhất cho `PlantKG.uid`. Chạy lại cùng dữ liệu sẽ cập nhật theo ID và không tạo bản sao.

Để xem đồ thị con của bệnh mốc sương trong Neo4j Browser:

```cypher
MATCH path = (:PlantKG:Disease {uid: 'disease:Late_blight'})-[*1..2]->()
RETURN path
LIMIT 30
```
