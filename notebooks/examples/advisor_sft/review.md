# Báo cáo rà soát bộ dữ liệu huấn luyện LoRA (`advisor_sft`)

## 1. Thống kê số lượng mẫu theo bệnh và tập dữ liệu

Tổng cộng **460 mẫu** hỏi–đáp tiếng Việt có căn cứ, chia theo tỷ lệ **80% Train (368 mẫu) / 20% Validation (92 mẫu)** theo nhóm tình huống (`group_id`). Toàn bộ biến thể và câu hỏi nối tiếp thuộc cùng một nhóm tình huống được giữ nguyên trong cùng một tập để tránh rò rỉ dữ liệu.

| Mã bệnh | Tên tiếng Việt | Train | Valid | Tổng | Ghi chú |
|---|---|---:|---:|---:|---|
| `Bacterial_spot` | Bệnh đốm vi khuẩn | 40 | 10 | 50 | Đủ 50 mẫu đa dạng từ `kg.json` + `Bacterial_spot.md` |
| `Early_blight` | Bệnh đốm vòng (cháy lá sớm) | 40 | 10 | 50 | Đủ 50 mẫu đa dạng từ `kg.json` + `Early_blight.md` |
| `Late_blight` | Bệnh mốc sương (sương mai) | 40 | 10 | 50 | Đủ 50 mẫu đa dạng từ `kg.json` + `Late_blight.md` |
| `Leaf_Mold` | Bệnh mốc lá | 40 | 10 | 50 | Đủ 50 mẫu đa dạng từ `kg.json` + `Leaf_Mold.md` |
| `Septoria_leaf_spot` | Bệnh đốm lá Septoria | 40 | 10 | 50 | Đủ 50 mẫu đa dạng từ `kg.json` + `Septoria_leaf_spot.md` |
| `Spider_mites` | Nhện đỏ hai chấm | 40 | 10 | 50 | Đủ 50 mẫu đa dạng từ `kg.json` + `Spider_mites.md` |
| `Target_Spot` | Bệnh đốm mắt cua (đốm đích) | 40 | 10 | 50 | Đủ 50 mẫu đa dạng từ `kg.json` + `Target_Spot.md` |
| `Yellow_Leaf_Curl_Virus` | Bệnh xoăn vàng lá do virus (TYLCV) | 40 | 10 | 50 | Đủ 50 mẫu đa dạng từ `kg.json` + `Yellow_Leaf_Curl_Virus.md` |
| `Mosaic_virus` | Bệnh khảm lá do virus (ToMV/TMV) | 40 | 10 | 50 | Đủ 50 mẫu đa dạng từ `kg.json` + `Mosaic_virus.md` |
| `healthy` | Cây khỏe mạnh | 8 | 2 | 10 | Thiếu tài liệu `manual/*.md`, chỉ có mục rỗng trong `kg.json` |
| **Tổng cộng** | | **368** | **92** | **460** | |

Phân bố theo nhóm nội dung:
- Nhận biết và giải thích triệu chứng (`symptom`): 102 mẫu
- Câu hỏi nối tiếp đa lượt (`followup`): 83 mẫu
- Thiếu dữ kiện hoặc bằng chứng thuộc cây trồng khác (`missing`): 83 mẫu
- Các bước quan sát hoặc chăm sóc canh tác (`care`): 75 mẫu
- Xử lý và cảnh báo an toàn (`treatment`): 62 mẫu
- So sánh các bệnh dễ nhầm (`comparison`): 55 mẫu

## 2. Các trường hợp cần rà soát trong kho tri thức nguồn

1. **Tên tác nhân ở `Mosaic_virus`**: `kg/kg.json` ghi `"pathogen": "Tomato mosaic virus (ToMV)"`, trong khi `name_vi` ghi `ToMV/TMV` và `kg/manual/Mosaic_virus.md` ghi `ToMV hoặc TMV`. Hai virus này gần nhau nhưng không đồng nhất hoàn toàn; hiện các mẫu giữ đúng cách ghi theo từng nguồn trích dẫn (`ToMV/TMV`).
2. **Vai trò `Imidacloprid` với `Mosaic_virus`**: `kg/manual/Mosaic_virus.md` nêu bệnh lây chủ yếu qua tiếp xúc cơ học và hạt giống, chỉ lây một phần qua rệp muội; `kg/kg.json` liệt kê `Imidacloprid` với ghi chú "trừ bọ phấn/rệp môi giới". Cần đảm bảo mô hình không tư vấn phun `Imidacloprid` mặc định khi ruộng không có côn trùng chích hút.
3. **Thiếu quy đổi bình 16L cho `Metalaxyl` và `Cymoxanil` (`Late_blight`)**: Khác với 10 hoạt chất còn lại có liều tham khảo theo bình 16L, hai hoạt chất này trong `kg/kg.json` chỉ ghi liều theo ha (`1.0–1.5 kg/ha` và `1.0–1.2 kg/ha`, "dùng dạng phối hợp theo nhãn thương phẩm đăng ký"). Bộ dữ liệu không tự suy diễn mức gam/bình 16L và có mẫu riêng hướng dẫn đọc nhãn thương phẩm.
4. **Lớp `healthy` thiếu tài liệu hướng dẫn**: `kg/kg.json` chỉ có `visual_signs: []` và `treatments: []`, không có tệp `kg/manual/healthy.md`. Do không đủ bằng chứng đa dạng để tạo 50 mẫu khác nhau, chỉ xuất 10 mẫu có căn cứ (8 train, 2 valid).
5. **Phạm vi cảnh báo `KG-C01` vs các tệp manual**: `KG-C01` trong `kg/kg.json` áp dụng chung cho `mancozeb, chlorothalonil, copper_hydroxide` (tránh pha với thuốc tính kiềm mạnh), trong khi một số tệp manual chỉ nhắc lại phần tương ứng với hoạt chất của bệnh đó. Không có mâu thuẫn nội dung, chỉ khác mức độ chi tiết.

## 3. Kiểm tra chất lượng, loại trừ `exp3_questions.json` và giới hạn dữ liệu

- **Tương thích notebook (`notebooks/train_advisor_qlora.ipynb`)**: Đã kiểm tra cấu trúc UTF-8 JSONL (`prompt` kết thúc bằng `user`, `completion` có đúng 1 `assistant`, các mẫu nối tiếp có cặp `user`/`assistant` hợp lệ), không trùng lặp `prompt` trong và giữa hai tập, không rò rỉ `group_id` giữa `train.jsonl` và `valid.jsonl`.
- **Tính căn cứ và ID nguồn**: Toàn bộ 88 nguồn trong `sources.json` được trích nguyên văn từ `kg/kg.json`, `kg/manual/*.md` và `kg/SOURCES.md`. Kiểm tra tự động cho kết quả **0 lỗi** về mã nguồn trích dẫn (mọi `[ID]` trong câu trả lời đều tồn tại trong `sources.json` và có mặt ngay trong `prompt` của mẫu đó).
- **Loại trừ bộ đánh giá cuối (`experiments/exp3_questions.json`)**: Đã đối chiếu toàn bộ 30 câu hỏi trong `experiments/exp3_questions.json` và chỉnh sửa các câu có độ tương đồng từ vựng cao (Jaccard ≥ 0.55 cùng bệnh = 0 mẫu trùng).
- **Giới hạn dữ liệu**:
  - Toàn bộ bằng chứng chỉ áp dụng cho **cây cà chua**; các câu hỏi về cây trồng khác (ớt, dưa leo, khoai tây, cà tím, dâu tây...) đều được gán câu trả lời từ chối suy diễn và nêu rõ thiếu bằng chứng.
  - Bộ dữ liệu chưa bao gồm tình huống sử dụng tên thương phẩm cụ thể, do `kg/kg.json` chỉ lưu hoạt chất gốc và dạng công thức tham khảo (`WP, SC, WG, EC, SL`).
  - Trong môi trường hiện tại không kết nối Hugging Face để chạy trực tiếp tokenizer của `Qwen/Qwen3-4B-Instruct-2507`; độ dài tối đa đo được là **578 từ / 2.969 ký tự**, dự kiến nằm dưới ngưỡng `MAX_LENGTH = 1024` của notebook. Cần chạy ô kiểm tra tokenizer trong `notebooks/train_advisor_qlora.ipynb` khi mở trên Colab/Kaggle trước khi huấn luyện.
