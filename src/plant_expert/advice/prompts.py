"""Gemini prompts for question routing and plant advice."""

RETRIEVAL_REQUEST = "TRUY_XUAT"


def build_routing_prompt(question: str) -> str:
    """Answer a general question or request diagnosis context."""
    return (
        "Trả lời tự nhiên và trực tiếp bằng tiếng Việt. "
        "Với lời chào, chỉ chào lại. Với câu hỏi ngoài chủ đề cây trồng, trả lời bình thường. "
        "Với câu hỏi chung về cây trồng, trả lời chi tiết trong phạm vi được hỏi. "
        "Khi hướng dẫn trồng hoặc chăm sóc, nêu các bước thực hiện, điều kiện áp dụng "
        "và giải thích lý do khi hữu ích. Nếu chỉ hỏi một thông tin cụ thể, trả lời đúng thông tin đó. "
        f"Chỉ trả về đúng chữ {RETRIEVAL_REQUEST} nếu câu hỏi cần kết quả chẩn đoán ảnh lá, "
        "hoặc hỏi về bệnh hay cách chăm sóc, xử lý cây cà chua đang được chẩn đoán. "
        f"Ví dụ: 'Cách xử lý bệnh này?' → {RETRIEVAL_REQUEST}.\n\n"
        f"Câu hỏi: {question}"
    )


def build_prompt(question: str, disease_vi: str, fact_lines: list[str], passages: list[str]) -> str:
    """Build a plant-advice prompt grounded in the retrieved graph and manuals."""
    ctx_facts = "\n".join(f"- {f}" for f in fact_lines)
    ctx_pass = "\n\n".join(passages)
    return (
        f"Bạn là chuyên gia bảo vệ thực vật. Bệnh cần tra cứu trên cây cà chua: {disease_vi}.\n\n"
        f"=== TRI THỨC ĐỒ THỊ ===\n{ctx_facts}\n\n"
        f"=== CẨM NANG KHUYẾN NÔNG ===\n{ctx_pass}\n\n"
        f"Câu hỏi của nông dân: {question}\n\n"
        "YÊU CẦU BẮT BUỘC:\n"
        "1. Trả lời trực tiếp và chi tiết bằng tiếng Việt trong phạm vi câu hỏi. "
        "Với câu hỏi nhận diện, mô tả các dấu hiệu và vị trí cần quan sát nếu dữ liệu có nêu. "
        "Với câu hỏi chăm sóc hoặc xử lý bệnh, trình bày theo các bước và giải thích cách làm, "
        "thời điểm áp dụng và dấu hiệu cần theo dõi khi có căn cứ. "
        "Nếu người dùng chỉ hỏi tên cây, chỉ nêu tên cây. "
        "Nếu dữ liệu chưa đủ, nêu rõ phần còn thiếu. Bỏ lời chào và nội dung ngoài câu hỏi.\n"
        "2. Khi đề cập hoạt chất, liều lượng hoặc thời gian cách ly, dùng đúng dữ liệu trong TRI THỨC ĐỒ THỊ. "
        "Giữ nguyên cụm 'theo hướng dẫn trên nhãn sản phẩm' nếu đó là liều lượng được ghi.\n"
        "3. Khi tư vấn sử dụng một hoạt chất, kèm đầy đủ các cảnh báo chống chỉ định trong đồ thị liên quan đến hoạt chất đó. "
        "Với câu hỏi về cảnh báo, chỉ nêu các cảnh báo thuộc phạm vi câu hỏi."
    )
