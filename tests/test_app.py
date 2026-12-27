from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from plant_expert.advice import graphrag

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_app_supports_chat_without_detector(tmp_path, monkeypatch):
    monkeypatch.setenv("PLANT_DETECTION_ARTIFACTS", str(tmp_path))
    monkeypatch.setenv("PLANT_CHAT_DB", str(tmp_path / "chat.sqlite3"))
    monkeypatch.setenv("PLANT_USE_DOC_RAG", "0")

    def generate(prompt):
        if prompt.endswith("Câu hỏi: Trồng khoai tây bắt đầu từ đâu?"):
            return "Hãy chọn giống khoai tây phù hợp."
        if prompt.endswith("Câu hỏi: Còn tưới nước thì sao?"):
            assert "Trồng khoai tây bắt đầu từ đâu?" in prompt
            return "Hãy theo dõi độ ẩm đất."
        return "TRUY_XUAT"

    monkeypatch.setattr(graphrag, "ollama_generate", generate)
    app = AppTest.from_file(str(APP_PATH)).run()
    assert not app.exception
    assert any("detector.pt" in info.value for info in app.info)

    for question, answer in [
        ("Trồng khoai tây bắt đầu từ đâu?", "Hãy chọn giống khoai tây phù hợp."),
        ("Còn tưới nước thì sao?", "Hãy theo dõi độ ẩm đất."),
        ("Ảnh lá này bị gì?", "Bạn hãy mô tả cây trồng, triệu chứng và vị trí xuất hiện để mình tư vấn."),
    ]:
        app.chat_input[0].set_value(question).run()
        assert not app.exception
        assert app.chat_message[-1].markdown[0].value == answer

    reopened = AppTest.from_file(str(APP_PATH))
    reopened.query_params["chat"] = app.query_params["chat"]
    reopened.run()
    assert not reopened.exception
    assert len(reopened.chat_message) == 6
    assert not AppTest.from_file(str(APP_PATH)).run().chat_message


@pytest.mark.parametrize("has_classifier", [True, False])
def test_app_requires_both_models_for_leaf_images(tmp_path, monkeypatch, has_classifier):
    monkeypatch.setenv("PLANT_DETECTION_ARTIFACTS", str(tmp_path))
    monkeypatch.setenv("PLANT_CHAT_DB", str(tmp_path / "chat.sqlite3"))
    classifier = tmp_path / "classifier.pt"
    monkeypatch.setenv("PLANT_CLASSIFIER_CHECKPOINT", str(classifier))
    (tmp_path / "detector.pt").touch()
    (tmp_path / "config.json").touch()
    if has_classifier:
        classifier.touch()

    app = AppTest.from_file(str(APP_PATH)).run()
    assert not app.exception
    if has_classifier:
        assert app.get("file_uploader")[0].label == "Tải ảnh cây trồng"
        assert all("Phân loại" not in option.label for option in app.checkbox)
    else:
        assert not app.get("file_uploader")
        assert any("classifier.pt" in info.value for info in app.info)
    assert len(app.chat_input) == 1
