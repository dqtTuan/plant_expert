"""Prompts for question routing and plant advice."""

RETRIEVAL_REQUEST = "TRUY_XUAT"


def build_routing_prompt(question: str, recent_questions: tuple[str, ...] = ()) -> str:
    """Answer a text question or ask for a description of the image."""
    history = ""
    if recent_questions:
        history = "Các câu hỏi gần đây, theo thứ tự:\n"
        history += "\n".join(f"- {previous[:500]}" for previous in recent_questions[-4:]) + "\n\n"
    return (
        "Trả lời câu hỏi cuối tự nhiên và trực tiếp bằng tiếng Việt. "
        "Với lời chào, chỉ chào lại. Với câu hỏi ngoài chủ đề cây trồng, trả lời bình thường. "
        "Với câu hỏi chung về cây trồng, trả lời theo đúng loại cây được hỏi, kể cả khi người dùng đổi cây. "
        "Nếu câu hỏi nối tiếp không nêu tên cây, suy ra từ chủ đề gần nhất. "
        "Hỏi làm rõ khi có nhiều cây có thể là đối tượng của câu hỏi. "
        "Với câu hỏi về triệu chứng trên một cây khác, nêu khả năng và hỏi thêm dữ kiện cần thiết. "
        "Chỉ hướng dẫn dùng thuốc cụ thể khi có dữ kiện phù hợp với đúng cây và tình trạng.\n"
        f"Chỉ trả về đúng chữ {RETRIEVAL_REQUEST} khi câu hỏi phụ thuộc vào nội dung ảnh "
        "và người dùng chưa mô tả triệu chứng bằng văn bản. "
        f"Ví dụ: 'Cây trong ảnh này bị gì?' → {RETRIEVAL_REQUEST}. "
        "'Khoai tây trồng thế nào?' hoặc 'Còn tưới nước thì sao?' sau câu hỏi về khoai tây "
        "→ trả lời về khoai tây. 'Cà chua thường cần chăm sóc thế nào?' → trả lời kiến thức chung.\n\n"
        f"{history}Câu hỏi: {question}"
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
