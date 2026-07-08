import importlib

import backend.api.routes.kg as kg_routes


def test_kg_graph_requires_auth(anon_client, monkeypatch):
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    res = anon_client.get("/api/kg/graph")
    assert res.status_code == 401


def test_kg_satellites_requires_auth(anon_client, monkeypatch):
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    assert anon_client.get("/api/kg/satellites").status_code == 401
    assert anon_client.get("/api/kg/products").status_code == 401
    assert anon_client.get("/api/kg/satellites/INSAT-3D").status_code == 401


def test_kg_graph_returns_data(client, monkeypatch):
    monkeypatch.setattr(
        kg_routes, "get_kg_graph_data",
        lambda: {"nodes": [{"id": 1, "label": "INSAT-3D", "type": "Satellite", "properties": {}}], "edges": []},
    )
    res = client.get("/api/kg/graph")
    assert res.status_code == 200
    assert res.json()["nodes"][0]["label"] == "INSAT-3D"


def test_kg_graph_degrades_gracefully(client, monkeypatch):
    def boom():
        raise RuntimeError("neo4j down")

    monkeypatch.setattr(kg_routes, "get_kg_graph_data", boom)
    res = client.get("/api/kg/graph")
    assert res.status_code == 200
    assert res.json()["nodes"] == []
    assert "error" in res.json()


def test_kg_satellites_503_when_neo4j_down(client, monkeypatch):
    def boom():
        raise RuntimeError("cannot resolve address")

    monkeypatch.setattr(kg_routes, "get_kg_satellites", boom)
    res = client.get("/api/kg/satellites")
    assert res.status_code == 503


def test_satellite_detail_404_for_unknown(client, monkeypatch):
    monkeypatch.setattr(kg_routes, "get_kg_satellite_detail", lambda name: None)
    assert client.get("/api/kg/satellites/NOPE").status_code == 404


def test_satellite_detail_returns_payload(client, monkeypatch):
    monkeypatch.setattr(
        kg_routes, "get_kg_satellite_detail",
        lambda name: {"name": "INSAT-3D", "payloads": [], "products": [{"name": "SST", "parameters": [], "regions": [], "algorithms": []}]},
    )
    res = client.get("/api/kg/satellites/insat-3d")
    assert res.status_code == 200
    assert res.json()["name"] == "INSAT-3D"


def test_retrieve_module_imports_without_env(monkeypatch):
    """Guard the lazy-load refactor: importing retrieve must not require
    GEMINI_API_KEY, the FAISS index, or any model download."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    import rag_pipeline.retrieve as retrieve

    importlib.reload(retrieve)
    assert retrieve.vectorstore_status() in ("loaded", "available", "missing")
    # Re-import to restore normal module state for other tests
    importlib.reload(retrieve)
