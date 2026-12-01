from unittest.mock import MagicMock

import pytest

from plant_expert.data.neo4j_connection import connect_neo4j, main


def setup_driver(monkeypatch):
    monkeypatch.delenv("NEO4J_PASSWORD", raising=False)
    driver = MagicMock()
    factory = MagicMock(return_value=driver)
    monkeypatch.setattr("neo4j.GraphDatabase.driver", factory)
    monkeypatch.setenv("NEO4J_URI", "neo4j+s://801041a7.databases.neo4j.io")
    monkeypatch.setenv("NEO4J_USERNAME", "801041a7")
    monkeypatch.setattr("plant_expert.data.neo4j_connection.NEO4J_PASSWORD", "test-password")
    return driver, factory


def test_connection_accepts_environment_password_and_cli_overrides(monkeypatch):
    driver, factory = setup_driver(monkeypatch)
    monkeypatch.setenv("NEO4J_PASSWORD", "environment-test-password")
    assert connect_neo4j(uri="neo4j+s://example.com", username="other-user") is driver
    factory.assert_called_once_with(
        "neo4j+s://example.com", auth=("other-user", "environment-test-password"),
        connection_timeout=15,
    )


def test_connect_verifies_credentials(monkeypatch):
    driver, factory = setup_driver(monkeypatch)
    assert connect_neo4j() is driver
    factory.assert_called_once_with(
        "neo4j+s://801041a7.databases.neo4j.io",
        auth=("801041a7", "test-password"), connection_timeout=15,
    )
    driver.verify_connectivity.assert_called_once_with()
    driver.close.assert_not_called()


def test_failed_connection_closes_driver(monkeypatch):
    driver, _ = setup_driver(monkeypatch)
    driver.verify_connectivity.side_effect = RuntimeError("Unavailable")
    with pytest.raises(RuntimeError, match="Unavailable"):
        connect_neo4j()
    driver.close.assert_called_once_with()


def test_authentication_failure_has_clear_message(monkeypatch):
    driver, _ = setup_driver(monkeypatch)
    error = RuntimeError("Unauthorized")
    error.code = "Neo.ClientError.Security.Unauthorized"
    driver.verify_connectivity.side_effect = error
    with pytest.raises(SystemExit, match="Authentication failed"):
        main()
    driver.close.assert_called_once_with()


def test_main_checks_selected_database_without_writing(monkeypatch, capsys):
    driver, _ = setup_driver(monkeypatch)
    monkeypatch.setenv("NEO4J_DATABASE", "test-db")
    driver.__enter__.return_value = driver
    driver.execute_query.return_value = ([{"connection_ok": 1}], None, None)
    main()
    driver.execute_query.assert_called_once_with(
        "RETURN 1 AS connection_ok", database_="test-db",
    )
    driver.__exit__.assert_called_once()
    assert "connection_ok = 1" in capsys.readouterr().out
