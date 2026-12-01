from pathlib import Path
import json
import numpy as np
import torch
from streamlit.testing.v1 import AppTest

from plant_expert import graphrag, vision
from plant_expert.kg import CLASSES, build_graph, load_kg
from plant_expert.vision import build_model

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_without_artifacts_shows_error(tmp_path, monkeypatch):
    monkeypatch.setenv("PLANT_ARTIFACTS", str(tmp_path))
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)
    assert not at.exception
    assert len(at.error) == 1


def test_app_retrieves_advice_after_active_questions(tmp_path, monkeypatch):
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
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=20)
    assert not at.exception
    assert len(at.error) == 0

    probabilities = np.full(len(CLASSES), 0.05)
    probabilities[CLASSES.index("Late_blight")] = 0.35
    probabilities[CLASSES.index("Early_blight")] = 0.25
    monkeypatch.setattr(vision, "diagnose", lambda *args: {"p_mean": probabilities, "H": 2.0, "MI": 0.1})
    advise = graphrag.advise

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(graphrag, "advise", lambda q, disease, kg, graph, _: advise(
        q, disease, kg, graph, None,
    ))

    at.selectbox[0].select_index(1).run()
    assert any("Information Gain" in caption.value for caption in at.caption)
    for _ in range(3):
        at.button[-1].click().run()
        assert not at.exception
    at.text_input[0].set_value("Cach xu ly?")
    at.button[-1].click().run()
    assert not at.exception
    result = at.session_state.advice
    assert result["fallback"]
    assert result["facts"] and result["passages"]
    assert any("Gemini" in caption.value for caption in at.caption)

    def unavailable_graph(_disease):
        raise ValueError("Không tìm thấy bệnh trong Neo4j")

    monkeypatch.setattr(graphrag, "disease_subgraph", unavailable_graph)
    at.button[-1].click().run()
    assert not at.exception
    assert len(at.error) == 1
    assert "Neo4j" in at.error[0].value
    assert at.session_state.advice is None
