from pathlib import Path
import json
from shutil import copyfile
import numpy as np
import pytest
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from plant_expert.advice import graphrag
from plant_expert.diagnosis import bayes, vision
from plant_expert.data.kg import CLASSES, build_graph, likelihood_matrix, load_kg
from plant_expert.diagnosis.vision import build_model

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_without_artifacts_shows_error(tmp_path, monkeypatch):
    monkeypatch.setenv("PLANT_ARTIFACTS", str(tmp_path))
    monkeypatch.setenv("PLANT_CHAT_DB", str(tmp_path / "chat.sqlite3"))
    monkeypatch.setattr(graphrag, "ollama_generate", lambda _: "Hãy chọn giống khoai tây phù hợp.")
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)
    assert not at.exception
    assert len(at.error) == 1
    assert len(at.chat_input) == 1
    assert not at.chat_input[0].proto.disabled
    at.chat_input[0].set_value("Trồng khoai tây bắt đầu từ đâu?").run()
    assert at.chat_message[-1].markdown[0].value == "Hãy chọn giống khoai tây phù hợp."


@pytest.mark.parametrize("backend", ["local", "neo4j"])
def test_app_retrieves_advice_after_active_questions(tmp_path, monkeypatch, backend):
    app_path = tmp_path / "app.py"
    copyfile(APP_PATH, app_path)
    (tmp_path / "kg").mkdir()
    copyfile(Path(APP_PATH).parent / "kg/kg.json", tmp_path / "kg/kg.json")
    (tmp_path / "samples").mkdir()
    Image.new("RGB", (16, 16), "green").save(tmp_path / "samples/leaf.png")
    kg = load_kg(Path(APP_PATH).parent / "kg/kg.json")
    graph_calls = []

    def read_graph(disease):
        graph_calls.append(disease)
        return graphrag.subgraph(build_graph(kg), disease)

    monkeypatch.setattr(graphrag, "disease_subgraph", read_graph)
    m = build_model(len(CLASSES), p_drop=0.3, pretrained=False)
    torch.save(m.state_dict(), tmp_path / "model.pt")
    cfg = {
        "architecture": vision.ARCHITECTURE,
        "classes": CLASSES,
        "tau": 1.5,
        "p_drop": 0.3,
        "img_size": 64,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("PLANT_ARTIFACTS", str(tmp_path))
    monkeypatch.setenv("PLANT_CHAT_DB", str(tmp_path / "chat.sqlite3"))
    if backend == "neo4j":
        monkeypatch.setenv("PLANT_GRAPH_BACKEND", "neo4j")
    else:
        monkeypatch.delenv("PLANT_GRAPH_BACKEND", raising=False)
    at = AppTest.from_file(str(app_path))
    at.run(timeout=20)
    assert not at.exception
    assert len(at.error) == 0

    probabilities = np.full(len(CLASSES), 0.05)
    probabilities[CLASSES.index("Late_blight")] = 0.35
    probabilities[CLASSES.index("Early_blight")] = 0.25
    monkeypatch.setattr(vision, "diagnose", lambda *args: {"p_mean": probabilities, "H": 2.0, "MI": 0.1})
    advise = graphrag.advise

    def unavailable_model(_prompt):
        raise graphrag.OllamaError("Ollama offline")

    monkeypatch.setattr(graphrag, "ollama_generate", lambda _: "TRUY_XUAT")
    monkeypatch.setattr(graphrag, "advise", lambda q, disease, kg, graph, _: advise(
        q, disease, kg, graph, None, generate=unavailable_model,
    ))

    at.selectbox[0].select_index(0).run()
    assert any("Information Gain" in caption.value for caption in at.caption)
    assert not at.chat_input[0].proto.disabled
    assert len(at.metric) == 3
    assert len(at.get("vega_lite_chart")) == 2
    for _ in range(3):
        next(button for button in at.button if button.label == "Không rõ").click().run()
        assert not at.exception
    assert any("Chưa đủ bằng chứng" in warning.value for warning in at.warning)
    assert not any(button.label == "Xem hướng xử lý" for button in at.button)
    at.chat_input[0].set_value("Ảnh lá này bị gì?").run()
    assert "hoàn tất chẩn đoán" in at.chat_message[-1].markdown[0].value
    assert not graph_calls

    next(button for button in at.button if button.label == "Đặt lại hỏi đáp").click().run()
    _, likelihoods = likelihood_matrix(kg, CLASSES)
    for _ in range(3):
        dialogue = at.session_state["dialogue"]
        symptom = bayes.next_question(dialogue, likelihoods)
        if symptom is None:
            break
        late_blight = CLASSES.index("Late_blight")
        response = max(("yes", "no"), key=lambda code: bayes.update(
            dialogue.post, likelihoods[symptom, dialogue.cand], code
        )[list(dialogue.cand).index(late_blight)])
        label = "Có" if response == "yes" else "Không"
        next(button for button in at.button if button.label == label).click().run()
    assert not at.chat_input[0].proto.disabled
    at.button(key="load_treatment_graph").click().run()
    assert len(at.get("graphviz_chart")) == 1
    assert 'Cảnh báo' in at.get("graphviz_chart")[0].proto.spec
    at.chat_input[0].set_value("Cach xu ly?").run()
    assert not at.exception
    assert len(at.chat_message) == 4
    assert len(at.expander) == 1
    assert any("Ollama" in caption.value for caption in at.caption)
    assert graph_calls == (["Late_blight", "Late_blight"] if backend == "neo4j" else [])
    source = "Neo4j" if backend == "neo4j" else "kg/kg.json"
    assert any(source in caption.value for caption in at.caption)

    def unexpected_routing(_prompt):
        raise AssertionError("The treatment button should use the confirmed diagnosis directly.")

    monkeypatch.setattr(graphrag, "ollama_generate", unexpected_routing)
    next(button for button in at.button if button.label == "Xem hướng xử lý").click().run()
    assert not at.exception
    assert len(at.chat_message[-1].expander) == 1
    if backend == "neo4j":
        def unavailable_graph(_disease):
            raise ValueError("Không tìm thấy bệnh trong Neo4j")

        monkeypatch.setattr(graphrag, "ollama_generate", lambda _: "TRUY_XUAT")
        monkeypatch.setattr(graphrag, "disease_subgraph", unavailable_graph)
        at.button(key="load_treatment_graph").click().run()
        assert len(at.get("graphviz_chart")) == 1
        assert any("bản đồ thị cục bộ" in caption.value for caption in at.caption)
        at.chat_input[0].set_value("Cach xu ly?").run()
        assert not at.exception
        assert "Neo4j" in at.chat_message[-1].markdown[0].value

    def answer_general_question(prompt):
        assert "Mancozeb" not in prompt
        if prompt.endswith("Câu hỏi: Khoai tây trồng thế nào?"):
            return "Bạn có thể bắt đầu bằng việc chọn giống khoai tây."
        if prompt.endswith("Câu hỏi: Còn tưới nước thì sao?"):
            assert "Khoai tây trồng thế nào?" in prompt
            return "Với khoai tây, hãy theo dõi độ ẩm đất trước khi tưới."
        assert prompt.endswith("Câu hỏi: 2 + 2 bằng bao nhiêu?")
        return "2 + 2 bằng 4."

    monkeypatch.setattr(graphrag, "ollama_generate", answer_general_question)
    for question, answer in [
        ("Khoai tây trồng thế nào?", "Bạn có thể bắt đầu bằng việc chọn giống khoai tây."),
        ("Còn tưới nước thì sao?", "Với khoai tây, hãy theo dõi độ ẩm đất trước khi tưới."),
        ("Xin chào!", "Xin chào!"),
        ("2 + 2 bằng bao nhiêu?", "2 + 2 bằng 4."),
    ]:
        at.chat_input[0].set_value(question).run()
        assert not at.exception
        assert not at.error
        assert not at.chat_message[-1].expander
        assert at.chat_message[-1].markdown[0].value == answer

    reopened = AppTest.from_file(str(app_path))
    reopened.query_params["chat"] = at.query_params["chat"]
    reopened.run()
    assert not reopened.exception
    assert len(reopened.chat_message) == (16 if backend == "neo4j" else 14)
    assert reopened.chat_message[-1].markdown[0].value == "2 + 2 bằng 4."

    separate = AppTest.from_file(str(app_path)).run()
    assert not separate.chat_message
