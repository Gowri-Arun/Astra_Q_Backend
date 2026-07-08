import os
import logging
from typing import List, Dict, Optional

from neo4j import GraphDatabase

logger = logging.getLogger(__name__)

_driver = None


def get_driver():
    global _driver
    if _driver is not None:
        return _driver

    uri = os.getenv("NEO4J_URI", "").strip()
    username = os.getenv("NEO4J_USERNAME", "").strip()
    password = os.getenv("NEO4J_PASSWORD", "").strip()

    if not uri or not username or not password:
        raise RuntimeError("NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD must be set")

    _driver = GraphDatabase.driver(uri, auth=(username, password))
    _driver.verify_connectivity()
    logger.info("Neo4j driver connected to %s", uri)
    return _driver


def close_driver():
    global _driver
    if _driver is not None:
        _driver.close()
        _driver = None


# ---------- Knowledge Graph exploration ----------

def get_kg_graph_data(limit: int = 200) -> Dict:
    driver = get_driver()
    with driver.session() as s:
        nodes_result = s.run(
            """
            MATCH (n)
            WHERE n:Satellite OR n:Product OR n:Parameter OR n:Region OR n:Payload OR n:Algorithm
            RETURN id(n) AS id, labels(n) AS labels, properties(n) AS props
            LIMIT $limit
            """,
            limit=limit,
        )
        nodes = []
        for r in nodes_result:
            props = dict(r["props"])
            nodes.append({
                "id": r["id"],
                "label": props.get("name", props.get("title", str(r["id"]))),
                "type": r["labels"][0] if r["labels"] else "Unknown",
                "properties": props,
            })

        edges_result = s.run(
            """
            MATCH (a)-[r]->(b)
            WHERE (a:Satellite OR a:Product OR a:Parameter OR a:Region OR a:Payload OR a:Algorithm)
              AND (b:Satellite OR b:Product OR b:Parameter OR b:Region OR b:Payload OR b:Algorithm)
            RETURN id(a) AS source, id(b) AS target, type(r) AS relationship
            LIMIT $limit
            """,
            limit=limit * 2,
        )
        edges = [{"source": r["source"], "target": r["target"], "label": r["relationship"]} for r in edges_result]

    return {"nodes": nodes, "edges": edges}


def get_kg_satellites() -> List[Dict]:
    driver = get_driver()
    with driver.session() as s:
        result = s.run(
            """
            MATCH (s:Satellite)
            OPTIONAL MATCH (s)-[:PRODUCES]->(p:Product)
            WITH s, collect(DISTINCT p.name) AS products
            RETURN s.name AS name, properties(s) AS props, products
            ORDER BY s.name
            """
        )
        satellites = []
        for r in result:
            props = dict(r["props"])
            props.pop("name", None)
            satellites.append({
                "name": r["name"],
                "products": r["products"],
                **props,
            })
        return satellites


def get_kg_satellite_detail(name: str) -> Optional[Dict]:
    """Full detail for one satellite: props, products (with parameters/regions),
    and payloads. Case-insensitive name match. Returns None if unknown."""
    driver = get_driver()
    with driver.session() as s:
        sat_result = s.run(
            """
            MATCH (s:Satellite)
            WHERE toLower(s.name) = toLower($name)
            OPTIONAL MATCH (s)-[:CARRIES]->(pl:Payload)
            WITH s, collect(DISTINCT properties(pl)) AS payloads
            RETURN s.name AS name, properties(s) AS props, payloads
            LIMIT 1
            """,
            name=name,
        )
        record = sat_result.single()
        if record is None:
            return None

        props = dict(record["props"])
        props.pop("name", None)
        payloads = [p for p in record["payloads"] if p]

        products_result = s.run(
            """
            MATCH (s:Satellite)-[:PRODUCES]->(p:Product)
            WHERE toLower(s.name) = toLower($name)
            OPTIONAL MATCH (p)-[:OBSERVES]->(param:Parameter)
            OPTIONAL MATCH (p)-[:COVERS]->(r:Region)
            OPTIONAL MATCH (p)-[:USES_ALGORITHM]->(a:Algorithm)
            WITH p,
                 collect(DISTINCT param.name) AS parameters,
                 collect(DISTINCT r.name) AS regions,
                 collect(DISTINCT a.name) AS algorithms
            RETURN p.name AS name, properties(p) AS props,
                   parameters, regions, algorithms
            ORDER BY p.name
            """,
            name=name,
        )
        products = []
        for r in products_result:
            p_props = dict(r["props"])
            p_props.pop("name", None)
            products.append({
                "name": r["name"],
                "parameters": [x for x in r["parameters"] if x],
                "regions": [x for x in r["regions"] if x],
                "algorithms": [x for x in r["algorithms"] if x],
                **p_props,
            })

    return {
        "name": record["name"],
        "payloads": payloads,
        "products": products,
        **props,
    }


def get_kg_products(satellite: Optional[str] = None) -> List[Dict]:
    driver = get_driver()
    with driver.session() as s:
        if satellite:
            result = s.run(
                """
                MATCH (s:Satellite)-[:PRODUCES]->(p:Product)
                WHERE toLower(s.name) = toLower($sat)
                OPTIONAL MATCH (p)-[:OBSERVES]->(param:Parameter)
                OPTIONAL MATCH (p)-[:COVERS]->(r:Region)
                WITH p, collect(DISTINCT param.name) AS parameters, collect(DISTINCT r.name) AS regions
                RETURN p.name AS name, properties(p) AS props, parameters, regions
                ORDER BY p.name
                """,
                sat=satellite,
            )
        else:
            result = s.run(
                """
                MATCH (p:Product)
                OPTIONAL MATCH (p)-[:OBSERVES]->(param:Parameter)
                OPTIONAL MATCH (p)-[:COVERS]->(r:Region)
                WITH p, collect(DISTINCT param.name) AS parameters, collect(DISTINCT r.name) AS regions
                RETURN p.name AS name, properties(p) AS props, parameters, regions
                ORDER BY p.name
                """
            )
        products = []
        for r in result:
            props = dict(r["props"])
            props.pop("name", None)
            products.append({
                "name": r["name"],
                "parameters": r["parameters"],
                "regions": r["regions"],
                **props,
            })
        return products
