from unittest.mock import MagicMock

import pytest

from plant_expert.data.neo4j import disease_subgraph
from plant_expert.advice.graphrag import facts


def test_reads_treatment_and_warning_from_selected_database(monkeypatch):
    driver = MagicMock()
    driver.__enter__.return_value = driver
    driver.execute_query.return_value = ([
        {"node": {"uid": "disease:Late_blight", "label": "Mốc sương"},
         "labels": ["PlantKG", "Disease"], "target": "ingredient:mancozeb",
         "rel": "TREATED_BY", "edge": {"edge_key": 0, "source": "reference"}},
        {"node": {"uid": "ingredient:mancozeb", "label": "Mancozeb"},
         "labels": ["ActiveIngredient", "PlantKG"], "target": "contra:c01",
         "rel": "RESTRICTED_WITH", "edge": {"edge_key": 0}},
        {"node": {"uid": "contra:c01", "label": "Không pha kiềm"},
         "labels": ["PlantKG", "Contraindication"], "target": None,
         "rel": None, "edge": None},
    ], None, None)
    monkeypatch.setattr("plant_expert.data.neo4j.connect_neo4j", lambda: driver)
    monkeypatch.setenv("NEO4J_DATABASE", "selected-db")
    graph = disease_subgraph("Late_blight")
    lines = facts(graph, "Late_blight")
    assert graph.number_of_nodes() == 3
    assert graph.number_of_edges() == 2
    assert graph.nodes["ingredient:mancozeb"]["type"] == "ActiveIngredient"
    assert any("Mancozeb" in line and "reference" in line for line in lines)
    assert any(line.startswith("CẢNH BÁO:") and "Không pha kiềm" in line for line in lines)
    assert driver.execute_query.call_args.kwargs == {
        "uid": "disease:Late_blight", "database_": "selected-db", "routing_": "r",
    }
    driver.__exit__.assert_called_once()


def test_missing_disease_reports_import_instruction(monkeypatch):
    driver = MagicMock()
    driver.__enter__.return_value = driver
    driver.execute_query.return_value = ([], None, None)
    monkeypatch.setattr("plant_expert.data.neo4j.connect_neo4j", lambda: driver)
    with pytest.raises(ValueError, match="import_neo4j.py"):
        disease_subgraph("Late_blight")
