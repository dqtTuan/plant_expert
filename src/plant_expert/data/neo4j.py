"""Read the imported PlantKG subgraph from Neo4j for GraphRAG."""
import os

import networkx as nx

from plant_expert.data.neo4j_connection import connect_neo4j


def disease_subgraph(disease_id: str) -> nx.MultiDiGraph:
    with connect_neo4j() as driver:
        records, _, _ = driver.execute_query(
            """
            MATCH (:PlantKG:Disease {uid: $uid})-[:CAUSED_BY|HAS_VISUAL_SIGN|TREATED_BY|RESTRICTED_WITH*0..2]->(n:PlantKG)
            WITH collect(DISTINCT n) AS nodes
            UNWIND nodes AS n
            OPTIONAL MATCH (n)-[r]->(m:PlantKG)
            WHERE m IN nodes
            RETURN properties(n) AS node, labels(n) AS labels,
                   m.uid AS target, type(r) AS rel, properties(r) AS edge
            """,
            uid=f"disease:{disease_id}",
            database_=os.getenv("NEO4J_DATABASE", "801041a7"),
            routing_="r",
        )
    graph = nx.MultiDiGraph()
    for record in records:
        node = dict(record["node"])
        uid = node.pop("uid")
        node["type"] = next(label for label in record["labels"] if label != "PlantKG")
        graph.add_node(uid, **node)
        if record["target"] is not None:
            edge = dict(record["edge"])
            key = edge.pop("edge_key", 0)
            graph.add_edge(uid, record["target"], key=key, rel=record["rel"], **edge)
    if f"disease:{disease_id}" not in graph:
        raise ValueError(f"Không tìm thấy bệnh {disease_id} trong Neo4j. Chạy scripts/import_neo4j.py để nhập dữ liệu.")
    return graph
