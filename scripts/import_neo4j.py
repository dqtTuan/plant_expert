"""Import the agricultural knowledge graph into Neo4j."""
import argparse
from collections import defaultdict
from getpass import getpass
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from plant_expert.kg import build_graph, load_kg


def import_graph(tx, graph):
    nodes = defaultdict(list)
    edges = defaultdict(list)
    for uid, data in graph.nodes(data=True):
        nodes[data["type"]].append({
            "uid": uid,
            "properties": {name: value for name, value in data.items() if name != "type"},
        })
    for source, target, key, data in graph.edges(keys=True, data=True):
        edges[data["rel"]].append({
            "source": source,
            "target": target,
            "edge_key": key,
            "properties": {name: value for name, value in data.items() if name != "rel"},
        })

    # Cypher labels and relationship types are interpolated for Neo4j 5 compatibility.
    for identifier in (*nodes, *edges):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", identifier):
            raise ValueError(f"Invalid graph label or relationship type: {identifier!r}")

    for label, rows in nodes.items():
        tx.run(f"""
            UNWIND $rows AS row
            MERGE (n:PlantKG {{uid: row.uid}})
            SET n:{label}, n += row.properties
        """, rows=rows).consume()

    for relationship, rows in edges.items():
        tx.run(f"""
            UNWIND $rows AS row
            MATCH (source:PlantKG {{uid: row.source}})
            MATCH (target:PlantKG {{uid: row.target}})
            MERGE (source)-[r:{relationship} {{edge_key: row.edge_key}}]->(target)
            SET r += row.properties
        """, rows=rows).consume()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", default=os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    parser.add_argument("--user", default=os.getenv("NEO4J_USER", "neo4j"))
    parser.add_argument("--database", default=os.getenv("NEO4J_DATABASE", "neo4j"))
    parser.add_argument("--kg", type=Path, default=ROOT / "kg/kg.json")
    args = parser.parse_args()

    try:
        from neo4j import GraphDatabase
        from neo4j.exceptions import DriverError, Neo4jError
    except ImportError:
        parser.exit(1, "Install the Neo4j driver first: python -m pip install neo4j\n")

    try:
        graph = build_graph(load_kg(str(args.kg)))
        password = os.getenv("NEO4J_PASSWORD") or getpass("Neo4j password: ")
        with GraphDatabase.driver(args.uri, auth=(args.user, password)) as driver:
            with driver.session(database=args.database) as session:
                session.run("""
                    CREATE CONSTRAINT plant_kg_uid IF NOT EXISTS
                    FOR (n:PlantKG) REQUIRE n.uid IS UNIQUE
                """).consume()
                session.execute_write(import_graph, graph)
    except (OSError, ValueError, DriverError, Neo4jError) as exc:
        parser.exit(1, f"Import failed: {exc}\n")

    print(f"Imported {graph.number_of_nodes()} nodes and {graph.number_of_edges()} relationships into {args.database}.")


if __name__ == "__main__":
    main()
