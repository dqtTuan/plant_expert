from pathlib import Path
import json
from shutil import copyfile
import numpy as np
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from plant_expert.advice import graphrag
from plant_expert.diagnosis import vision
from plant_expert.data.kg import CLASSES, build_graph, load_kg
from plant_expert.diagnosis.vision import build_model

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_without_artifacts_shows_error(tmp_path, monkeypatch):
    monkeypatch.setenv("PLANT_ARTIFACTS", str(tmp_path))
    monkeypatch.setenv("PLANT_CHAT_DB", str(tmp_path / "chat.sqlite3"))
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)
    assert not at.exception
    assert len(at.error) == 1
    assert len(at.chat_input) == 1


def test_app_retrieves_advice_after_active_questions(tmp_path, monkeypatch):
    app_path = tmp_path / "app.py"
    copyfile(APP_PATH, app_path)
    (tmp_path / "kg").mkdir()
    copyfile(Path(APP_PATH).parent / "kg/kg.json", tmp_path / "kg/kg.json")
    (tmp_path / "samples").mkdir()
    Image.new("RGB", (16, 16), "green").save(tmp_path / "samples/leaf.png")
    monkeypatch.setattr(graphrag, "disease_subgraph", lambda disease: graphrag.subgraph(
        build_graph(load_kg(Path(APP_PATH).parent / "kg/kg.json")), disease,
    ))
    m = build_model(len(CLASSES), p_drop=0.3, pretrained=False)
    torch.save(m.state_dict(), tmp_path / "model.pt")
    cfg = {
        "classes": CLASSES,
        "tau": 1.5,
        "p_drop": 0.3,
        "img_size": 64,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "bootstrap": True,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("PLANT_ARTIFACTS", str(tmp_path))
    monkeypatch.setenv("PLANT_CHAT_DB", str(tmp_path / "chat.sqlite3"))
    at = AppTest.from_file(str(app_path))
    at.run(timeout=20)
    assert not at.exception
    assert len(at.error) == 0

    probabilities = np.full(len(CLASSES), 0.05)
    probabilities[CLASSES.index("Late_blight")] = 0.35
    probabilities[CLASSES.index("Early_blight")] = 0.25
    monkeypatch.setattr(vision, "diagnose", lambda *args: {"p_mean": probabilities, "H": 2.0, "MI": 0.1})
    advise = graphrag.advise

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(graphrag, "gemini_generate", lambda _: "TRUY_XUAT")
    monkeypatch.setattr(graphrag, "advise", lambda q, disease, kg, graph, _: advise(
        q, disease, kg, graph, None,
    ))

    at.selectbox[0].select_index(0).run()
    assert any("Information Gain" in caption.value for caption in at.caption)
    for _ in range(3):
        at.button[-1].click().run()
        assert not at.exception
    at.chat_input[0].set_value("Cach xu ly?").run()
    assert not at.exception
    assert len(at.chat_message) == 2
    assert len(at.expander) == 1
    assert any("Gemini" in caption.value for caption in at.caption)

    def unavailable_graph(_disease):
        raise ValueError("Không tìm thấy bệnh trong Neo4j")

    monkeypatch.setattr(graphrag, "disease_subgraph", unavailable_graph)
    at.chat_input[0].set_value("Cach xu ly?").run()
    assert not at.exception
    assert "Neo4j" in at.chat_message[-1].markdown[0].value

    def answer_general_question(prompt):
        assert prompt.endswith("Câu hỏi: 2 + 2 bằng bao nhiêu?")
        assert "Mancozeb" not in prompt
        return "2 + 2 bằng 4."

    monkeypatch.setattr(graphrag, "gemini_generate", answer_general_question)
    for question, answer in [("Xin chào!", "Xin chào!"), ("2 + 2 bằng bao nhiêu?", "2 + 2 bằng 4.")]:
        at.chat_input[0].set_value(question).run()
        assert not at.exception
        assert not at.error
        assert not at.chat_message[-1].expander
        assert at.chat_message[-1].markdown[0].value == answer

    reopened = AppTest.from_file(str(app_path))
    reopened.query_params["chat"] = at.query_params["chat"]
    reopened.run()
    assert not reopened.exception
    assert len(reopened.chat_message) == 8
    assert reopened.chat_message[-1].markdown[0].value == "2 + 2 bằng 4."

    separate = AppTest.from_file(str(app_path)).run()
    assert not separate.chat_message
