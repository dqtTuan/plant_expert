"""Connect to Neo4j AuraDB; run this file to check database access."""
from contextlib import contextmanager
import os

NEO4J_PASSWORD = ""


def connect_neo4j(uri=None, username=None, password=None):
    """Return a verified driver. The caller must close it after use."""
    from neo4j import GraphDatabase

    uri = (uri or os.getenv("NEO4J_URI", 'neo4j+s://801041a7.databases.neo4j.io')).strip()
    username = username or os.getenv("NEO4J_USERNAME") or os.getenv("NEO4J_USER") or '801041a7'
    password = password if password is not None else (os.getenv("NEO4J_PASSWORD") or NEO4J_PASSWORD)
    if not password:
        raise ValueError("Database password cannot be empty.")

    driver = GraphDatabase.driver(uri, auth=(username, password), connection_timeout=15)
    try:
        driver.verify_connectivity()
    except Exception:
        driver.close()
        raise
    return driver


@contextmanager
def neo4j_session(uri=None, username=None, password=None, database=None):
    """Context manager yielding a verified Neo4j session."""
    with connect_neo4j(uri=uri, username=username, password=password) as driver:
        with driver.session(database=database or os.getenv("NEO4J_DATABASE", "neo4j")) as session:
            yield session


def main():
    try:
        with connect_neo4j() as driver:
            records, _, _ = driver.execute_query(
                "RETURN 1 AS connection_ok",
                database_=os.getenv("NEO4J_DATABASE", "801041a7"),
            )
            if records[0]["connection_ok"] != 1:
                raise RuntimeError("Unexpected connection check result.")
    except ImportError:
        raise SystemExit("Install driver: .venv\\Scripts\\python -m pip install neo4j")
    except Exception as exc:
        if getattr(exc, "code", None) == "Neo.ClientError.Security.Unauthorized":
            raise SystemExit(
                "Authentication failed. Check the database username and password "
                "for the selected instance. The Aura website password is different."
            )
        raise SystemExit(f"Connection failed: {exc}")
    print("Neo4j connection successful: connection_ok = 1")


if __name__ == "__main__":
    main()
