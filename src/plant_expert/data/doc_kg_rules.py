"""Extract document KG relations from explicit Vietnamese sentence patterns."""
from __future__ import annotations

import json
import re
import shutil
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from plant_expert.data.doc_config import DocRAGSettings, entity_uid, load_doc_settings, load_jsonl
from plant_expert.data.doc_kg import parse_and_validate

KG_PATH = Path(__file__).resolve().parents[3] / "kg" / "kg.json"
CROPS = (
    "táo cảnh", "táo gai", "táo", "anh đào ngọt", "anh đào chua", "anh đào", "cam",
    "ngô", "bắp", "nho", "đào", "ớt chuông", "khoai tây", "bí đỏ", "bí ngô", "dâu tây", "cà chua",
)
CROP_NAMES = {"bắp": "Ngô", "bí ngô": "Bí đỏ"}
# Only documents whose opening text confirms a single disease topic are eligible
# for implicit subjects. General manuals and multi-disease publications stay out.
SINGLE_TOPIC_DOCS = {
    "apple_scab_purdue_home_orchard": ("bệnh ghẻ táo", "táo"),
    "cherry_powdery_mildew_utah_state": ("bệnh phấn trắng", "anh đào"),
    "corn_gray_leaf_spot_purdue": ("bệnh đốm lá xám", "ngô"),
    "grape_black_rot_osu": ("bệnh thối đen", "nho"),
    "grape_black_rot_ut_extension": ("bệnh thối đen", "nho"),
    "peach_bacterial_spot_kstate": ("bệnh đốm vi khuẩn", "đào"),
    "peach_bacterial_spot_ut_sp277i": ("bệnh đốm vi khuẩn", "đào"),
    "pepper_bacterial_spot_uf_ifas": ("bệnh đốm vi khuẩn", "ớt chuông"),
    "potato_early_blight_uidaho": ("bệnh đốm vòng", "khoai tây"),
    "potato_tomato_late_blight_purdue_bp80w": ("bệnh mốc sương", "khoai tây"),
    "tomato_bacterial_spot_uw_madison": ("bệnh đốm vi khuẩn", "cà chua"),
    "tomato_leaf_mold_uiuc": ("bệnh mốc lá", "cà chua"),
    "tomato_yellow_leaf_curl_ctahr_hawaii": ("xoăn vàng lá", "cà chua"),
    "tomato_yellow_leaf_curl_ut_extension": ("xoăn vàng lá", "cà chua"),
}
# A reviewed rule matches only its own source chunk and only while the quoted
# evidence is still present. The target can shorten the evidence for graph display.
REVIEWED_RULES = {
    "apple_cedar_apple_rust_kstate::p001_c03": ("bệnh gỉ sắt táo", "Táo", [
        ("HAS_SYMPTOM", "Symptom", "đốm vàng cam trên mặt trên lá", "các đốm màu vàng cam tươi có đường kính khoảng 1/8 đến 1/4 inch hình thành trên mặt trên của lá"),
    ]),
    "apple_cedar_apple_rust_kstate::p002_c02": ("bệnh gỉ sắt táo", "Táo", [
        ("HAS_MEASURE", "Treatment", "tránh trồng táo ngay sát cây bách xù", "chủ nhà vẫn nên tránh trồng táo hoặc táo cảnh ra hoa ngay sát cạnh cây bách xù"),
    ]),
    "apple_scab_purdue_home_orchard::p001_c02": ("bệnh ghẻ táo", "Táo", [
        ("HAS_SYMPTOM", "Symptom", "lá vàng rồi rụng", "Lá bị nhiễm bệnh chuyển sang màu vàng rồi rụng — một triệu chứng điển hình của bệnh ghẻ táo"),
    ]),
    "apple_scab_purdue_home_orchard::p002_c02": ("bệnh ghẻ táo", "Táo", [
        ("HAS_MEASURE", "Treatment", "bố trí khoảng cách trồng và cắt tỉa để tán thông thoáng", "bố trí khoảng cách trồng cây hợp lý và áp dụng kỹ thuật cắt tỉa đúng cách để tán cây thông thoáng"),
    ]),
    "cherry_powdery_mildew_utah_state::p001_c01": ("bệnh phấn trắng", "Anh đào", [
        ("CAUSED_BY", "Pathogen", "Podosphaera cerasi", "Bệnh phấn trắng trên cây anh đào ngọt và anh đào chua do nấm gây bệnh Podosphaera cerasi gây ra"),
    ]),
    "cherry_powdery_mildew_utah_state::p004_c04": ("bệnh phấn trắng", "Anh đào", [
        ("HAS_MEASURE", "Treatment", "loại bỏ chồi vượt vào mùa xuân", "Trong suốt mùa xuân, hãy loại bỏ các chồi vượt"),
        ("HAS_WARNING", "Warning", "tránh bón phân quá mức", "Do đó, không nên bón phân quá mức"),
    ]),
    "corn_gray_leaf_spot_purdue::p003_c04": ("bệnh đốm lá xám", "Ngô", [
        ("HAS_MEASURE", "Treatment", "luân canh với cây khác ngô để ngắt nguồn bệnh", "Khuyến cáo luân canh một năm không trồng ngô, tiếp theo là làm đất để ngăn ngừa bệnh phát triển ở vụ ngô kế tiếp"),
    ]),
    "grape_black_rot_osu::p002_c02": ("bệnh thối đen", "Nho", [
        ("HAS_MEASURE", "Treatment", "lấp đất lên quả khô để hạn chế phát tán bào tử", "Biện pháp làm đất nhằm lấp đất lên các xác quả khô giúp ngăn chặn sự phát tán bào tử"),
        ("HAS_MEASURE", "Treatment", "kiểm soát cỏ dại và cắt tỉa để tán thông thoáng", "Kiểm soát cỏ dại và cắt tỉa hợp lý giúp tạo sự thông thoáng tốt"),
    ]),
    "EN_nho_cam_nang_IPM_UC::p081_c00": ("bệnh phấn trắng", "Nho", [
        ("HAS_MEASURE", "Treatment", "kiểm tra mặt dưới lá gốc để sớm phát hiện bào tử nấm", "hãy kiểm tra vườn nho để phát hiện sự hiện diện của bệnh phấn trắng bằng cách thu ngẫu nhiên 10 đến 15 lá gốc từ khoảng 20 cây nho và quan sát mặt dưới lá để tìm bào tử nấm phấn trắng"),
    ]),
    "potato_early_blight_uidaho::p003_c03": ("bệnh đốm vòng", "Khoai tây", [
        ("HAS_MEASURE", "Treatment", "bón phân và lập lịch tưới phù hợp", "Bón phân hợp lý, lập lịch tưới tiêu phù hợp và quản lý các bệnh hại khác như bệnh héo rũ Verticillium giúp giảm căng thẳng cho cây và giảm mức độ nặng của bệnh đốm vòng"),
    ]),
    "potato_tomato_late_blight_purdue_bp80w::p002_c02": ("bệnh mốc sương", "Khoai tây", [
        ("HAS_MEASURE", "Treatment", "tiêu hủy cây khoai tây mọc tự phát từ củ sót", "Tiêu hủy các cây khoai tây mọc tự phát từ củ sót (volunteer) vào năm tới ngay khi chúng vừa mọc lên"),
    ]),
    "potato_tomato_late_blight_purdue_bp80w::p001_c03": ("bệnh mốc sương", "Khoai tây", [
        ("HAS_SYMPTOM", "Symptom", "ở ẩm độ cao, vết xanh lục đến nâu trên lá có thể có viền tơ trắng", "Trong điều kiện ẩm độ cao, các vết bệnh có màu từ xanh lục đến nâu trên lá có thể có viền tơ nấm màu trắng của tác nhân gây bệnh mốc sương bao quanh"),
    ]),
    "potato_tomato_late_blight_purdue_bp80w::p001_c04": ("bệnh mốc sương", "Cà chua", [
        ("HAS_SYMPTOM", "Symptom", "vết bệnh trên lá có viền tơ nấm trắng", "Vết bệnh mốc sương trên lá cây cà chua này có viền màu trắng ở mép vết bệnh, đó chính là tơ của tác nhân gây bệnh"),
        ("HAS_WARNING", "Warning", "tránh ăn quả có vết bệnh", "hãy tránh ăn những quả cà chua có vết bệnh"),
    ]),
    "potato_tomato_late_blight_purdue_bp80w::p002_c03": ("bệnh mốc sương", "Cà chua", [
        ("HAS_MEASURE", "Treatment", "kiểm tra cây giống và chỉ mua cây giống khỏe", "Kiểm tra kỹ cây giống đem trồng vào mùa xuân để phát hiện sớm triệu chứng bệnh. Chỉ mua những cây giống khỏe mạnh, sinh trưởng tốt"),
    ]),
    "peach_bacterial_spot_ut_sp277i::p002_c01": ("bệnh đốm vi khuẩn", "Đào", [
        ("HAS_MEASURE", "Treatment", "chọn giống đào có khả năng kháng tốt hơn", "Một số giống kháng tốt hơn bao gồm Bell of Georgia, Biscoe, Harken, Loring, Madison, Ranger, Redhaven, Redskin và Sunhaven"),
    ]),
    "pepper_bacterial_spot_uf_ifas::p002_c02": ("bệnh đốm vi khuẩn", "Ớt chuông", [
        ("HAS_SYMPTOM", "Symptom", "vết úng nước có quầng xanh đậm trên lá", "trên lá ớt biểu hiện tình trạng úng nước (quầng xanh đậm bao quanh vết bệnh màu nâu vàng nhạt)"),
    ]),
    "pepper_bacterial_spot_uf_ifas::p004_c00": ("bệnh đốm vi khuẩn", "Ớt chuông", [
        ("HAS_MEASURE", "Treatment", "luân canh để hạn chế cây mọc tự nhiên và tàn dư ký chủ", "Khuyến cáo thực hiện luân canh đồng ruộng để tránh cây mọc tự nhiên từ vụ trước và tàn dư cây ký chủ"),
        ("HAS_WARNING", "Warning", "tránh tưới phun mưa từ trên cao khi có thể", "cần tránh tưới phun mưa từ trên cao bất cứ khi nào có thể"),
    ]),
    "tomato_bacterial_spot_uw_madison::p001_c02": ("bệnh đốm vi khuẩn", "Cà chua", [
        ("HAS_SYMPTOM", "Symptom", "vết tròn nhỏ trên lá, đôi khi úng nước", "Trên lá, bệnh xuất hiện dưới dạng các vết tròn nhỏ (đường kính nhỏ hơn ⅛ inch), đôi khi có dạng úng nước"),
    ]),
    "tomato_bacterial_spot_uw_madison::p001_c05": ("bệnh đốm vi khuẩn", "Cà chua", [
        ("HAS_MEASURE", "Treatment", "loại bỏ cây có triệu chứng khỏi vườn hoặc nhà kính", "Hãy loại bỏ các cây có triệu chứng bệnh khỏi vườn hoặc nhà kính của bạn để ngăn ngừa vi khuẩn lây lan sang các cây khỏe mạnh"),
    ]),
    "tomato_bacterial_spot_uw_madison::p002_c01": ("bệnh đốm vi khuẩn", "Cà chua", [
        ("HAS_MEASURE", "Treatment", "sử dụng dây tưới nhỏ giọt hoặc ống tưới thấm", "hãy sử dụng dây tưới nhỏ giọt hoặc ống tưới thấm"),
        ("HAS_WARNING", "Warning", "tránh chạm hoặc chăm sóc cây khi cây đang ướt", "không chạm vào hoặc chăm sóc cây khi cây đang ướt"),
    ]),
    "tomato_leaf_mold_uiuc::p001_c01": ("bệnh mốc lá", "Cà chua", [
        ("HAS_SYMPTOM", "Symptom", "mảng nấm màu xám tím dưới lá", "Mặt dưới lá thường xuất hiện các mảng nấm mốc màu xám tím"),
        ("CAUSED_BY", "Pathogen", "Fulvia fulva", "Bệnh mốc lá, do nấm Fulvia fulva (tên đồng danh Cladosporium fulvum) gây ra"),
    ]),
    "tomato_leaf_mold_uiuc::p002_c02": ("bệnh mốc lá", "Cà chua", [
        ("HAS_MEASURE", "Treatment", "thông gió tốt và tránh vùng khí tù đọng", "Lưu thông không khí bằng quạt để loại bỏ các túi khí tù đọng"),
    ]),
    "EN_ca_chua_dom_mat_cua_UF_IFAS::p001_c02": ("bệnh đốm mắt cua", "Cà chua", [
        ("HAS_SYMPTOM", "Symptom", "vết lan rộng có tâm nâu nhạt đến xám và vòng đồng tâm sẫm", "phần tâm vết bệnh chuyển sang màu nâu nhạt đến xám với các vòng đồng tâm sẫm màu ở phía ngoài"),
    ]),
    "EN_ca_chua_dom_mat_cua_UF_IFAS::p004_c00": ("bệnh đốm mắt cua", "Cà chua", [
        ("HAS_MEASURE", "Treatment", "luân canh với cây ngoài họ Cà và dùng cây giống sạch bệnh", "luân canh ruộng cà chua với các cây trồng không thuộc họ Cà (Solanaceae), khởi đầu bằng cây giống sạch bệnh và khỏe mạnh"),
    ]),
    "tomato_blight_target_spot_uky::p001_c04": ("bệnh đốm vòng", "Cà chua", [
        ("HAS_SYMPTOM", "Symptom", "vết nhỏ màu nâu đen, tròn đến bầu dục trên lá già", "Bệnh đốm vòng (Alternaria linariae) bắt đầu bằng những vết bệnh (đốm) nhỏ, màu nâu đen, hình tròn đến hình bầu dục trên các lá già"),
    ]),
    "tomato_blight_target_spot_uky::p002_c06": ("bệnh đốm vòng", "Cà chua", [
        ("HAS_MEASURE", "Treatment", "luân canh tránh cà chua và cây họ Cà là ký chủ", "Không trồng cà chua ở cùng một vị trí trong 2 năm liên tiếp. Đối với bệnh đốm vòng, cũng cần tránh trồng khoai tây, cà tím hoặc ớt trong chu kỳ luân canh 2 năm"),
    ]),
    "tomato_early_blight_septoria_kstate::p001_c01": ("bệnh đốm lá septoria", "Cà chua", [
        ("HAS_SYMPTOM", "Symptom", "đốm nhỏ, úng nước trên lá phía dưới", "Triệu chứng của bệnh đốm lá Septoria ban đầu xuất hiện dưới dạng các đốm nhỏ, úng nước trên các lá phía dưới"),
    ]),
    "tomato_blight_target_spot_uky::p002_c05": ("bệnh đốm lá septoria", "Cà chua", [
        ("HAS_MEASURE", "Treatment", "chọn giống cà chua kháng Septoria nếu có", "giống kháng bệnh đốm lá Septoria cũng có nhưng ít phổ biến hơn"),
    ]),
    "tomato_yellow_leaf_curl_ut_extension::p001_c03": ("xoăn vàng lá", "Cà chua", [
        ("HAS_SYMPTOM", "Symptom", "vàng lá, xoăn lá và lá cuốn hình chén", "Các triệu chứng bao gồm vàng lá, xoăn lá và mo lá (cuốn cong hình chén)"),
    ]),
    "tomato_yellow_leaf_curl_ut_extension::p002_c05": ("xoăn vàng lá", "Cà chua", [
        ("HAS_MEASURE", "Treatment", "trồng cây con sạch virus và không nhiễm bọ phấn trắng", "Trồng cây con cấy chuyển sạch virus và không nhiễm bọ phấn trắng"),
        ("HAS_WARNING", "Warning", "tránh nhập cây giống từ vùng xác nhận có TYLCV và bọ phấn trắng", "Không nhập cây giống từ các vùng đã xác nhận có sự xuất hiện của TYLCV và bọ phấn trắng"),
    ]),
    "squash_cucurbit_powdery_mildew_uiuc_rpd925::p001_c00": ("bệnh phấn trắng", "Bí đỏ", [
        ("AFFECTS", "Crop", "Bí đỏ", "Bệnh phấn trắng, do hai loài nấm Podosphaera xanthii (đồng danh Sphaerotheca fuliginea) và Erysiphe cichoracearum gây ra, là một trong những bệnh quan trọng trên cây họ Bầu bí"),
        ("CAUSED_BY", "Pathogen", "Podosphaera xanthii", "Bệnh phấn trắng, do hai loài nấm Podosphaera xanthii (đồng danh Sphaerotheca fuliginea) và Erysiphe cichoracearum gây ra"),
    ]),
    "squash_cucurbit_powdery_mildew_uiuc_rpd925::p001_c02": ("bệnh phấn trắng", "Bí đỏ", [
        ("HAS_SYMPTOM", "Symptom", "lớp nấm mốc dạng phấn màu trắng trên hai mặt lá, cuống lá và thân", "Bệnh phấn trắng được chẩn đoán dựa vào lớp nấm mốc dạng phấn màu trắng trên các mô thực vật. Lớp nấm dạng phấn phát triển trên cả hai mặt lá, cuống lá và thân cây"),
    ]),
    "squash_cucurbit_powdery_mildew_uiuc_rpd925::p002_c00": ("bệnh phấn trắng", "Bí đỏ", [
        ("HAS_MEASURE", "Treatment", "trồng giống kháng bệnh, kiểm tra hàng tuần từ giai đoạn đậu quả và phun thuốc trừ nấm phủ đều mặt dưới lá", "Bệnh phấn trắng có thể được quản lý hiệu quả bằng cách trồng các giống kháng bệnh và phun thuốc trừ nấm"),
    ]),
    "squash_cucurbit_powdery_mildew_uiuc_rpd925::p002_c01": ("bệnh phấn trắng", "Bí đỏ", [
        ("HAS_MEASURE", "Treatment", "phối hợp thuốc trừ nấm nội hấp với tiếp xúc và luân phiên cơ chế tác động", "nên phối hợp sử dụng thuốc trừ nấm nội hấp cùng với thuốc trừ nấm tiếp xúc, đồng thời luân phiên các loại thuốc trừ nấm nội hấp có cơ chế tác động khác nhau"),
    ]),
    "citrus_hlb_symptoms_uf_ifas_pp327::p001_c00": ("bệnh vàng lá gân xanh", "Cam", [
        ("AFFECTS", "Crop", "Cam", "thường được gọi là bệnh vàng lá gân xanh (citrus greening) Là bệnh do vi khuẩn gây ra"),
    ]),
    "citrus_hlb_symptoms_uf_ifas_pp327::p001_c01": ("bệnh vàng lá gân xanh", "Cam", [
        ("HAS_SYMPTOM", "Symptom", "vàng loang lổ không đối xứng qua gân chính trên lá, gân lá hóa bần", "Kiểu vàng loang lổ (không đối xứng qua gân chính) xuất hiện ở cả mặt trên và mặt dưới lá Gân lá hóa bần"),
        ("HAS_SYMPTOM", "Symptom", "quả bị lệch, nhỏ, biến dạng và đảo ngược màu sắc khi chín", "quả bị lệch, kích thước nhỏ hoặc còi cọc, biến dạng, đảo ngược màu sắc khi chín"),
    ]),
    "citrus_hlb_psyllid_uc_ipm::p001_c02": ("bệnh vàng lá gân xanh", "Cam", [
        ("CAUSED_BY", "Pathogen", "Candidatus Liberibacter asiaticus", "loài côn trùng này là môi giới truyền vi khuẩn Candidatus Liberibacter"),
    ]),
    "VN_cam_greening_quy_trinh_Cuc_BVTV::p003_c01": ("bệnh vàng lá gân xanh", "Cam", [
        ("HAS_MEASURE", "Treatment", "tạo tán tỉa cành thông thoáng, tiêu hủy cây bệnh nặng và luân canh 2–3 năm ở vùng nhiễm nặng", "tiêu hủy cây bị bệnh nặng không có khả năng phục hồi sau đó xử lý bằng vôi bột hoặc các chế phẩm sinh học"),
        ("HAS_WARNING", "Warning", "không bón quá nhiều phân đạm để cây ra lộc non tập trung", "bón phân cân đối và vừa đủ, không quá nhiều phân đạm để cây ra lộc non tập trung"),
    ]),
    "VN_cam_greening_quy_trinh_Cuc_BVTV::p003_c02": ("bệnh vàng lá gân xanh", "Cam", [
        ("HAS_MEASURE", "Treatment", "đặt bẫy dính màu vàng diệt rầy chổng cánh khi cây ra lộc", "Sử dụng bẫy dính màu vàng diệt côn trùng môi giới truyền bệnh, thời điểm đặt bẫy là khi trưởng thành rầy chổng cánh, rệp xuất hiện"),
    ]),
    "EN_dau_tay_cam_nang_IPM_Kentucky::p005_c00": ("bệnh cháy lá dâu tây", "Dâu tây", [
        ("AFFECTS", "Crop", "Dâu tây", "Bệnh cháy lá (Diplocarpon earliana)"),
        ("CAUSED_BY", "Pathogen", "Diplocarpon earliana", "Bệnh cháy lá (Diplocarpon earliana)"),
        ("HAS_SYMPTOM", "Symptom", "đốm có tâm đen, lan rộng loang lổ, mô lá nâu khô và mép lá uốn cong lên", "các đốm phát triển phần tâm màu đen với các khối bào tử sẫm màu. Khi các đốm mở rộng, chúng trở nên không đều hoặc loang lổ; mô lá chuyển sang màu nâu và khô lại; mép lá thường uốn cong lên trên"),
        ("HAS_MEASURE", "Treatment", "bắt đầu với vật liệu trồng sạch bệnh", "Quản lý—Bắt đầu với vật liệu trồng sạch bệnh"),
    ]),
    "EN_dau_tay_cam_nang_IPM_Kentucky::p005_c01": ("bệnh cháy lá dâu tây", "Dâu tây", [
        ("HAS_MEASURE", "Treatment", "vệ sinh đồng ruộng, loại bỏ lá bệnh và tăng thông thoáng giúp lá nhanh khô", "Thực hiện vệ sinh đồng ruộng đúng cách; loại bỏ lá bị nhiễm bệnh và tàn dư. Tăng cường lưu thông không khí để giúp lá nhanh khô"),
    ]),
    "apple_fruit_diseases_black_rot_uky::p002_c00": ("bệnh thối đen", "Táo", [
        ("AFFECTS", "Crop", "Táo", "Bệnh thối đen (Botryosphaeria obtusa)"),
        ("CAUSED_BY", "Pathogen", "Botryosphaeria obtusa", "Bệnh thối đen (Botryosphaeria obtusa)"),
        ("HAS_SYMPTOM", "Symptom", "vết thối ở phần đài hoa có vòng xen kẽ đen–nâu, chấm đen nhỏ, vết cứng không lõm", "Bệnh thối đen trên quả thường phát triển ở phần đài hoa (đầu hoa) của quả. Khi vết thối lan rộng, bệnh thường có đặc trưng là một chuỗi các dải vòng xen kẽ từ màu đen đến nâu"),
    ]),
    "apple_fruit_diseases_black_rot_uky::p001_c01": ("bệnh thối đen", "Táo", [
        ("HAS_MEASURE", "Treatment", "phòng ngừa bằng biện pháp canh tác và thuốc trừ nấm sau khi chẩn đoán chính xác", "nhiều loại bệnh có thể được phòng ngừa bằng các biện pháp canh tác và (tùy chọn) thuốc trừ nấm"),
    ]),
    "corn_northern_leaf_blight_common_rust_cornell::p002_c00": ("bệnh cháy lá phương bắc", "Ngô", [
        ("AFFECTS", "Crop", "Ngô", "Bệnh cháy lá lớn ngô Exserohilum turcicum"),
        ("CAUSED_BY", "Pathogen", "Exserohilum turcicum", "Bệnh cháy lá lớn ngô Exserohilum turcicum"),
    ]),
    "corn_northern_leaf_blight_common_rust_cornell::p002_c01": ("bệnh cháy lá phương bắc", "Ngô", [
        ("HAS_SYMPTOM", "Symptom", "vết bệnh hình bầu dục thuôn (hình điếu xì gà) màu nâu vàng nhạt dài 1–6 inch", "Vết bệnh hình bầu dục thuôn (hình điếu xì gà) màu nâu vàng nhạt dài 1–6 inch"),
        ("HAS_MEASURE", "Treatment", "sử dụng giống lai kháng bệnh", "Sử dụng giống lai kháng bệnh"),
    ]),
    "corn_northern_leaf_blight_common_rust_cornell::p002_c05": ("bệnh gỉ sắt thông thường", "Ngô", [
        ("CAUSED_BY", "Pathogen", "Puccinia sorghi", "Puccinia sorghi"),
        ("HAS_SYMPTOM", "Symptom", "ổ bào tử hình bầu dục màu cam đỏ xuất hiện trên cả hai mặt lá", "các ổ bào tử hình bầu dục chứa bào tử màu cam đỏ xuất hiện trên cả hai mặt lá"),
        ("HAS_MEASURE", "Treatment", "chọn giống chống chịu và cân nhắc phun thuốc trừ nấm", "chọn giống chống chịu và cân nhắc phun thuốc trừ nấm"),
    ]),
    "grape_canker_esca_diseases_ucanr::p001_c03": ("bệnh esca", "Nho", [
        ("AFFECTS", "Crop", "Nho", "là tác nhân gây bệnh Esca (hay bệnh sởi đen – black measles)"),
        ("CAUSED_BY", "Pathogen", "Phaeoacremonium spp.", "nhiều loài thuộc chi Phaeoacremonium là tác nhân gây bệnh Esca"),
    ]),
    "grape_canker_esca_diseases_ucanr::p001_c06": ("bệnh esca", "Nho", [
        ("HAS_SYMPTOM", "Symptom", "vệt nâu đen trong mạch gỗ, mảng vàng úa và hoại tử dạng vằn hổ trên lá, đốm sởi trên quả", "Các triệu chứng của bệnh Esca bao gồm sự xuất hiện của các đốm hoặc vệt màu nâu đến đen trong mạch gỗ, các mảng vàng úa và hoại tử dạng “vằn hổ” trên lá và sự hình thành các đốm hoại tử hay “vết sởi” trên quả nho"),
    ]),
    "grape_canker_esca_diseases_ucanr::p002_c03": ("bệnh esca", "Nho", [
        ("HAS_MEASURE", "Treatment", "cắt tỉa khi thời tiết khô ráo, gần thời điểm bật mầm hoặc áp dụng cắt tỉa hai lần", "Cắt tỉa cây nho trong điều kiện thời tiết khô ráo là rất quan trọng vì lượng bào tử nấm phát tán trong không khí vào thời điểm này gần như không có"),
    ]),
    "tomato_mosaic_tobamovirus_uky::p001_c03": ("bệnh khảm lá", "Cà chua", [
        ("AFFECTS", "Crop", "Cà chua", "Các triệu chứng này có thể bao gồm khảm lá"),
        ("HAS_SYMPTOM", "Symptom", "khảm lá xanh–vàng xen kẽ, đốm loang không đều, lá nhăn biến dạng và cây còi cọc", "Các triệu chứng này có thể bao gồm khảm lá (các mảng màu xanh lục bình thường, xanh lục nhạt và vàng xen kẽ nhau; Hình 1A), đốm loang (các mảng sáng và tối phân bố không đều; Hình 1B), cây còi cọc"),
    ]),
    "tomato_mosaic_tobamovirus_uky::p003_c01": ("bệnh khảm lá", "Cà chua", [
        ("HAS_MEASURE", "Treatment", "đào bỏ cả rễ cây có triệu chứng, cho vào túi kín và tiêu hủy xa khu vực sản xuất", "Khi phát hiện các triệu chứng virus trên một cây cụ thể, hãy đào bỏ cây đó (bao gồm cả bộ rễ) nhẹ nhàng hết mức có thể và cho vào túi kín để mang đi tiêu hủy"),
    ]),
    "tomato_mosaic_tobamovirus_uky::p003_c02": ("bệnh khảm lá", "Cà chua", [
        ("HAS_MEASURE", "Treatment", "rửa sạch tay và khử trùng dụng cụ cắt tỉa giữa các cây", "Sau khi loại bỏ các cây có triệu chứng bệnh, hãy rửa sạch tay và thiết bị thật kỹ để loại bỏ các hạt virus. Dụng cụ cắt tỉa cần được khử trùng giữa các lần thao tác trên từng cây"),
    ]),
    "tomato_spider_mites_ksu::p003_c01": ("nhện đỏ hai chấm", "Cà chua", [
        ("AFFECTS", "Crop", "Cà chua", "Nhện đỏ hai chấm (Tetranychus urticae) là loài nhện hại chính tấn công cây cà chua trong nhà kính"),
        ("CAUSED_BY", "Pathogen", "Tetranychus urticae", "Nhện đỏ hai chấm (Tetranychus urticae)"),
    ]),
    "tomato_spider_mites_ksu::p003_c03": ("nhện đỏ hai chấm", "Cà chua", [
        ("HAS_SYMPTOM", "Symptom", "bạc lá, đốm lấm tấm xám bạc đến vàng úa và có mạng tơ trên lá, thân khi mật độ cao", "chích hút ở mặt dưới lá cà chua gây hiện tượng bạc lá, đốm lấm tấm (các đốm màu xám bạc đến vàng) và đốm vàng úa"),
    ]),
    "tomato_spider_mites_ksu::p006_c01": ("nhện đỏ hai chấm", "Cà chua", [
        ("HAS_MEASURE", "Treatment", "kiểm tra mặt dưới lá hàng tuần bằng kính lúp và rà soát cây giống trước khi đưa vào nhà kính", "Tiến hành kiểm tra trực quan cây cà chua mỗi tuần một lần bằng cách quan sát cả mặt trên và mặt dưới lá cà chua"),
    ]),
    "tomato_spider_mites_ksu::p006_c02": ("nhện đỏ hai chấm", "Cà chua", [
        ("HAS_WARNING", "Warning", "không bón thừa phân đạm vì làm nhện đỏ hai chấm phát triển và sinh sản mạnh", "không nên bón thừa phân đạm cho cây cà chua vì cây có hàm lượng đạm cao sẽ thúc đẩy sự phát triển và sinh sản của các loài sâu và nhện gây hại, chẳng hạn như rệp muội, nhện đỏ hai chấm và bọ phấn trắng"),
    ]),
}
EXTRA_DISEASES = (
    "bệnh gỉ sắt mộc qua", "bệnh gỉ sắt táo gai", "bệnh gỉ sắt táo", "bệnh gỉ sắt thông thường",
    "bệnh ghẻ táo", "bệnh ghẻ", "bệnh thối đen", "bệnh phấn trắng", "bệnh vàng lá gân xanh",
    "bệnh greening", "bệnh đốm lá xám", "bệnh cháy lá phương bắc", "bệnh sọc lá vi khuẩn",
    "bệnh cháy lá", "bệnh đốm lá", "bệnh đốm lá vi khuẩn", "bệnh esca", "bệnh thán thư",
    "bệnh héo xanh vi khuẩn", "bệnh héo fusarium", "bệnh sương mai", "bệnh thối rễ",
    "bệnh mốc sương", "bệnh đốm vòng", "bệnh xoăn vàng lá", "bệnh khảm lá", "bệnh mốc lá",
    "bệnh gỉ sắt", "bệnh chấm đen", "bệnh loét thân", "bệnh suy thoái nho non", "bệnh pierce",
    "bệnh đốm mắt cua", "bệnh cháy lá dâu tây", "bệnh thối trái", "bệnh thối quả",
    "bệnh đốm đen", "bệnh đốm nâu", "bệnh đốm lá và thối cành", "bệnh chết khô cành",
    "bệnh héo đốm cà chua", "bệnh khảm vàng", "bệnh thối cổ rễ", "bệnh thối thân",
    "bệnh chết cành", "bệnh thối rễ và thối cổ rễ", "bệnh thối chùm botrytis",
)
SENTENCE_BOUNDARY = re.compile(
    r"(?<=[!?])\s+|(?<!spp\.)(?<!sp\.)(?<=\.)\s+(?=[A-ZÀ-ỸĐ0-9])|\n\s*(?=[•–-])"
)
UNSURE = re.compile(
    r"\b(?:không|chưa|nghi ngờ|giả thuyết|có thể|có khả năng|có lẽ|được cho là|tương tự|"
    r"nhầm lẫn|phân biệt|lo ngại|thử nghiệm|đang nghiên cứu)\b", re.I
)
COMPARISON = re.compile(r"\b(?:so với|thay vì|tuy nhiên|mặc dù|ngoại trừ|trừ khi|đối với)\b", re.I)
REFERENCE = re.compile(r"https?://|\bdoi\s*:|^\s*(?:hình|bảng)\s+\d+\s*[.:]|tài liệu tham khảo", re.I)
NON_ASSERTIVE_SYMPTOM = re.compile(
    r"^(?:của\b|nhiễm bệnh\b)|\b(?:như thế nào|là gì|hình ảnh minh họa)\b|[?]", re.I
)
EXTERNAL_USE = re.compile(r"\b(?:đăng ký|được phép|được phê duyệt|liều lượng|cách ly)\b", re.I)
SYMPTOM_SIGN = re.compile(
    r"\b(?:héo|đốm|vết|cháy|rụng|vàng|nâu|hoại tử|biến dạng|xoăn|quăn|lùn|còi cọc|"
    r"sưng|thối|khảm|sọc|bạc màu|lớp phấn|mốc trắng|u sùi|nứt|chảy gôm|dạng bột|nhăn nhúm|cuốn cong)\b", re.I
)
SYMPTOM_METHOD = re.compile(r"\b(?:ghép|phân lập|xét nghiệm|cần đánh giá|kiểm tra|chẩn đoán)\b", re.I)
SCIENTIFIC_NAME = r"(?-i:[A-Z][a-z]{2,}\s+(?:spp\.|sp\.|[a-z]{2,}(?:-[a-z]+)*))"
NONCHEMICAL_MEASURE = (
    r"(?:luân canh|vệ sinh|tiêu hủy|loại bỏ|cắt bỏ|tỉa bỏ|giảm mật độ|"
    r"tăng thông thoáng|cắt tỉa|kiểm tra cây giống|bố trí khoảng cách|"
    r"(?:sử dụng|trồng|chọn)\s+giống\s+kháng)"
)
SYMPTOM_SECTION = re.compile(
    r"\btriệu chứng(?:\s+(?:và dấu hiệu(?: bệnh)?|sớm|ban đầu|giai đoạn nặng|điển hình|đặc trưng))?"
    r"\s*(?::\s*|\s+)(?:các triệu chứng\s+)?(?:bao gồm|gồm|là|đặc trưng bởi|xuất hiện dưới dạng)?\s*", re.I
)
MANAGEMENT_SECTION = re.compile(r"\b(?:biện pháp (?:quản lý|canh tác|phòng trừ|phòng ngừa)|vệ sinh đồng ruộng|quản lý bệnh)\b", re.I)
RECOMMENDATION = re.compile(rf"(?:^|\b(?:cần|nên|hãy)\s+)(?P<target>{NONCHEMICAL_MEASURE}\b.*)$", re.I)
GENERAL_WARNING = re.compile(
    r"\b(?:luôn\s+đọc\s+kỹ\s+nhãn|tuân thủ\s+(?:đầy đủ\s+)?(?:mọi\s+)?hướng dẫn\s+trên\s+nhãn|"
    r"không\s+(?:nên|được)\s+phun\s+thuốc\s+khi)\b", re.I
)


def _alternatives(names) -> str:
    return "(?:" + "|".join(re.escape(name) for name in sorted(names, key=lambda name: (-len(name), name))) + ")"


def build_rules() -> tuple[dict[str, dict[str, str]], list[tuple[str, str, re.Pattern[str]]]]:
    kg = json.loads(KG_PATH.read_text(encoding="utf-8"))
    names = {name.casefold(): name.capitalize() for name in EXTRA_DISEASES}
    for disease in kg["diseases"]:
        canonical = disease["name_vi"]
        aliases = (canonical, disease["name_en"], canonical.removeprefix("Bệnh "))
        names.update((alias.casefold(), canonical) for alias in aliases)
    names["bệnh đốm mắt cua"] = names["target spot"]
    names["bệnh đốm lá vi khuẩn"] = names["bacterial spot"]
    names["xoăn vàng lá"] = names["bệnh xoăn vàng lá"]

    ingredients = {item["name"].casefold(): item["name"] for item in kg["ingredients"]}
    disease = rf"\b(?P<disease>{_alternatives(names)})\b"
    crop = rf"(?P<target>{_alternatives(CROPS)})\b(?!\s+(?:cảnh|dại|gai)\b)"
    on_crop = rf"(?:\s+trên\s+(?:cây\s+)?{_alternatives(CROPS)}\b)?"
    pathogen = rf"(?P<target>{SCIENTIFIC_NAME})"
    phrase = r"(?P<target>[^.!?;:\[\]]{8,110})"
    clause = phrase + r"(?=[.!?;]|$)"
    measure = rf"(?P<target>{NONCHEMICAL_MEASURE}\b[^.!?;:\[\]]{{0,85}})(?=[.!?;]|$)"
    ingredient = rf"\b(?P<ingredient>{_alternatives(ingredients)})\b"
    symptom_intro = r"triệu chứng(?:\s+(?:điển hình|đặc trưng|thường gặp|trên lá|trên quả|trên củ))?"
    definitions = [
        ("AFFECTS", "Crop", rf"{disease}\s+(?:thường\s+)?(?:gây hại|xuất hiện|phổ biến|xảy ra)\s+trên\s+(?:cây\s+)?{crop}"),
        ("AFFECTS", "Crop", rf"{disease}(?:\s+\([^()]+\))?\s+trên\s+(?:cây\s+)?{crop}"),
        ("AFFECTS", "Crop", rf"{disease}\s+(?:gây hại|hại)\s+(?:cây\s+)?{crop}"),
        ("CAUSED_BY", "Pathogen", rf"{disease}{on_crop},?\s+do\s+(?:tác nhân\s+)?(?:(?:loài\s+)?(?:nấm|vi khuẩn|vi rút|virus)(?:\s+gây bệnh)?\s*)?\(?{pathogen}\)?\s+gây ra\b"),
        ("CAUSED_BY", "Pathogen", rf"{disease}{on_crop}\s+(?:do|gây ra bởi)\s+(?:nấm|vi khuẩn)\s+{pathogen}(?=\s+gây\b|[,.;)]|$)"),
        ("CAUSED_BY", "Pathogen", rf"{disease}(?:\s+\([^()]+\))?{on_crop},?\s+do\s+(?:nấm|vi khuẩn)\s+{pathogen}(?=\s+gây\b|[,.;)]|$)"),
        ("CAUSED_BY", "Pathogen", rf"{disease}{on_crop}\s*[:–-]\s*(?:tác nhân gây bệnh\s*:\s*){pathogen}(?=$|[.,;)]|\s+triệu chứng\b)"),
        ("HAS_SYMPTOM", "Symptom", rf"{symptom_intro}\s+của\s+{disease}{on_crop}\s+(?:là|gồm|bao gồm)\s*:?\s*{clause}"),
        ("HAS_SYMPTOM", "Symptom", rf"triệu chứng(?:\s+(?:ban đầu|điển hình))?\s+của\s+{disease}{on_crop}\s+xuất hiện\s+(?:trên\s+(?:lá|quả|thân|rễ|củ)\s+)?dưới dạng\s+{clause}"),
        ("HAS_SYMPTOM", "Symptom", rf"{disease}{on_crop}\s*(?:[:–-]\s*)?(?:(?:có\s+)?(?:các\s+)?{symptom_intro}\s*(?:[:]|\blà\b|\bgồm\b|\bbao gồm\b)\s*|biểu hiện bằng\s+){clause}"),
        ("HAS_SYMPTOM", "Symptom", rf"^{phrase}\s+là\s+{symptom_intro}\s+của\s+{disease}\b"),
        ("HAS_MEASURE", "Treatment", rf"biện pháp\s+(?:phòng trừ|phòng ngừa|kiểm soát)\s+{disease}{on_crop}\s+(?:là|gồm|bao gồm)\s*:?\s*{measure}"),
        ("HAS_MEASURE", "Treatment", rf"^(?:để|nhằm)\s+(?:phòng trừ|phòng ngừa|kiểm soát)\s+{disease}{on_crop},\s*(?:cần|nên|hãy)\s+{measure}"),
        ("HAS_MEASURE", "Treatment", rf"^(?P<target>{NONCHEMICAL_MEASURE}\b[^.!?;:]{{0,70}}?)\s+(?:giúp|để)\s+(?:hạn chế|phòng trừ|phòng ngừa|kiểm soát)\s+{disease}{on_crop}\s*[.]?$"),
        ("TREATED_BY", "Ingredient", rf"^(?P<target>{_alternatives(ingredients)})\s+(?:có hiệu quả trong việc|được dùng để|được sử dụng để)\s+(?:phòng trừ|kiểm soát)\s+{disease}{on_crop}\s*[.]?$"),
        ("HAS_WARNING", "Warning", rf"^(?P<target>không\s+(?:nên|được)\s+(?:dùng|sử dụng|phun|pha)\s+(?:hoạt chất\s+)?{ingredient}\s+(?:khi|trên|với|trong)\b[^.!?;]{{5,75}})[.]?$"),
    ]
    return {"Disease": names, "Ingredient": ingredients}, [(rel, kind, re.compile(pattern, re.I)) for rel, kind, pattern in definitions]


def document_scopes(chunks: list[dict], names: dict[str, str]) -> dict[str, tuple[str, str]]:
    scopes = {}
    for chunk in chunks:
        doc_id = chunk["doc_id"]
        if doc_id not in SINGLE_TOPIC_DOCS or doc_id in scopes or int(chunk["page"]) != 1:
            continue
        alias, crop = SINGLE_TOPIC_DOCS[doc_id]
        title = " ".join(unicodedata.normalize("NFC", chunk["text"]).casefold().split())[:330]
        if re.search(rf"\b{re.escape(alias)}\b", title) and re.search(rf"\b{re.escape(crop)}\b", title):
            scopes[doc_id] = names[alias], chunk["chunk_id"]
    return scopes


def scoped_relations(text: str, names: dict[str, str], disease: str):
    """A verified topic supplies the subject only within a marked section of this chunk."""
    disease_mentions = re.compile(rf"\b{_alternatives(names)}\b", re.I)
    mentioned = {names[m[0].casefold()] for m in disease_mentions.finditer(text)}
    if mentioned - {disease}:
        return

    section = None
    symptoms_seen = measures_seen = 0
    for raw in SENTENCE_BOUNDARY.split(text):
        sentence = " ".join(raw.split())
        if REFERENCE.search(sentence) or COMPARISON.search(sentence) or sentence.endswith("?"):
            section = None
            continue
        symptom_heading = SYMPTOM_SECTION.search(sentence)
        management_heading = MANAGEMENT_SECTION.search(sentence)
        if management_heading:
            section = "management"
            sentence = sentence[management_heading.end():].strip(" :–-")
        elif symptom_heading:
            # Ignore incidental mentions such as "quan sát triệu chứng trên lá".
            prefix = sentence[:symptom_heading.start()].strip(" :–-")
            if prefix and not re.fullmatch(r"(?:các|một số)\b", prefix, re.I):
                continue
            section = "symptoms"
            sentence = sentence[symptom_heading.end():].strip(" :–-")
        if section == "symptoms" and symptoms_seen < 2:
            symptoms_seen += 1
            evidence = sentence.rstrip(".!? ")
            if not (UNSURE.search(evidence) or SYMPTOM_METHOD.search(evidence)):
                # Split only enumerations with separately recognizable signs.
                items = re.split(r"[;•]|,\s+(?=(?:cây|lá|quả|rễ|thân|cành)\s+(?:bị|có|xuất hiện|chuyển|rụng|héo)\b)", evidence, flags=re.I)
                for item in items:
                    target = item.strip(" ,–-")
                    if 8 <= len(target) <= 120 and SYMPTOM_SIGN.search(target) and not NON_ASSERTIVE_SYMPTOM.search(target):
                        yield "HAS_SYMPTOM", "Symptom", target, evidence
        elif section == "management" and measures_seen < 3:
            measures_seen += 1
            evidence = sentence.rstrip(".!? ")
            if GENERAL_WARNING.search(evidence) and 12 <= len(evidence) <= 120:
                if not EXTERNAL_USE.search(evidence):
                    yield "HAS_WARNING", "Warning", evidence, evidence
            if not (UNSURE.search(evidence) or EXTERNAL_USE.search(evidence)):
                action = RECOMMENDATION.search(evidence)
                if action and 8 <= len(action["target"]) <= 120:
                    yield "HAS_MEASURE", "Treatment", action["target"], evidence


def extract_chunk(chunk: dict, names: dict[str, dict[str, str]], rules: list, scope: tuple[str, str] | None = None) -> dict:
    text = unicodedata.normalize("NFC", chunk["text"])
    entities, relations = [], []
    for raw_sentence in SENTENCE_BOUNDARY.split(text):
        sentence = " ".join(raw_sentence.split())
        if REFERENCE.search(sentence) or sentence.endswith("?"):
            continue
        for rel, target_type, pattern in rules:
            if rel != "HAS_WARNING" and (UNSURE.search(sentence) or COMPARISON.search(sentence)):
                continue
            if rel in {"TREATED_BY", "HAS_WARNING"} and EXTERNAL_USE.search(sentence):
                continue
            for match in pattern.finditer(sentence):
                source_type = "Ingredient" if rel == "HAS_WARNING" else "Disease"
                source = names[source_type][match[source_type.casefold()].casefold()]
                target = match["target"].strip(" ,–-")
                if target_type == "Symptom" and (not SYMPTOM_SIGN.search(target) or SYMPTOM_METHOD.search(target)
                                                  or NON_ASSERTIVE_SYMPTOM.search(target)):
                    continue
                if rel == "HAS_WARNING" and (COMPARISON.search(target) or UNSURE.search(target[5:])):
                    continue
                if target_type == "Crop":
                    target = CROP_NAMES.get(target.casefold(), target.capitalize())
                if target_type == "Ingredient":
                    target = names["Ingredient"][target.casefold()]
                entities.extend(({"name": source, "type": source_type}, {"name": target, "type": target_type}))
                relations.append({"source": source, "rel": rel, "target": target, "note": match[0]})

    evidence_by_edge = {}
    if scope:
        disease, title_chunk_id = scope
        for rel, target_type, target, evidence in scoped_relations(text, names["Disease"], disease):
            entities.extend(({"name": disease, "type": "Disease"}, {"name": target, "type": target_type}))
            relations.append({"source": disease, "rel": rel, "target": target, "note": evidence})
            evidence_by_edge[(disease, rel, target)] = {"evidence": evidence, "scope_chunk_id": title_chunk_id}

    reviewed = REVIEWED_RULES.get(chunk["chunk_id"])
    if reviewed:
        alias, crop, rules_for_chunk = reviewed
        disease = names["Disease"][alias]
        normalized = " ".join(text.split())
        for rel, target_type, target, evidence in rules_for_chunk:
            if evidence.casefold() not in normalized.casefold():
                continue
            entities.extend(({"name": disease, "type": "Disease"}, {"name": target, "type": target_type}))
            relations.append({"source": disease, "rel": rel, "target": target, "note": evidence})
            evidence_by_edge[(disease, rel, target)] = {"evidence": evidence, "crop_hint": crop, "reviewed": True}

    entities, relations = parse_and_validate(json.dumps({"entities": entities, "relations": relations}, ensure_ascii=False))
    for relation in relations:
        key = relation["source"], relation["rel"], relation["target"]
        relation.update(evidence_by_edge.get(key, {"evidence": relation["note"]}))
        relation.setdefault("crop_hint", chunk["crop_hint"])
    return {
        **{key: chunk[key] for key in ("chunk_id", "doc_id", "page", "crop_hint")},
        "status": "ok",
        "entities": entities,
        "relations": relations,
    }


def extract_kg_rules(settings: DocRAGSettings | None = None, *, output: Path | None = None, replace: bool = False) -> Path:
    cfg = settings or load_doc_settings()
    chunks = load_jsonl(cfg.chunks_path)
    if not chunks:
        raise ValueError(f"Không có dữ liệu trong {cfg.chunks_path}")
    output = (output or cfg.triples_path).resolve()
    if output == cfg.chunks_path.resolve() or output.suffix.lower() != ".jsonl":
        raise ValueError("Chọn tệp JSONL đầu ra khác chunks.jsonl")
    if output.exists() and not replace:
        raise FileExistsError(f"{output} đã tồn tại. Dùng --replace để sao lưu và tạo lại.")

    names, rules = build_rules()
    scopes = document_scopes(chunks, names["Disease"])
    counts: Counter[str] = Counter()
    edges: set[tuple[str, str, str]] = set()
    coverage: dict[tuple[str, str], set[str]] = {}
    matched = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="kg_rules_", dir=output.parent) as work:
        pending = Path(work) / output.name
        with pending.open("w", encoding="utf-8") as stream:
            for chunk in chunks:
                row = extract_chunk(chunk, names, rules, scopes.get(chunk["doc_id"]))
                matched += bool(row["relations"])
                uids = {e["name"]: entity_uid(e["name"], e["type"]) for e in row["entities"]}
                for relation in row["relations"]:
                    rel = relation["rel"]
                    counts[rel] += 1
                    source_uid = uids[relation["source"]]
                    edges.add((source_uid, rel, uids[relation["target"]]))
                    if source_uid.startswith("disease:") and relation["crop_hint"].strip().casefold() not in ("", "chung"):
                        coverage.setdefault((relation["source"], relation["crop_hint"]), set()).add(rel)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        if output.exists():
            if not replace:
                raise FileExistsError(output)
            backup = Path(mkdtemp(prefix="backup_kg_", dir=output.parent)) / output.name
            shutil.copy2(output, backup)
            print(f"Bản sao lưu: {backup}")
        pending.replace(output)

    print(f"{output}: {len(chunks):,} đoạn, {matched:,} đoạn có quan hệ, {sum(counts.values()):,} quan hệ")
    print(f"Cạnh duy nhất: {len(edges):,}")
    unique_counts = Counter(rel for _, rel, _ in edges)
    for rel, count in sorted(counts.items()):
        print(f"  {rel}: {count:,} quan hệ, {unique_counts[rel]:,} cạnh duy nhất")
    complete = sorted(pair for pair, rels in coverage.items() if {"HAS_SYMPTOM", "HAS_MEASURE"} <= rels)
    print(f"Cặp bệnh–cây có cả triệu chứng và biện pháp: {len(complete)}/{len(coverage)}")
    for disease, crop in complete:
        print(f"  {crop}: {disease}")
    return output
