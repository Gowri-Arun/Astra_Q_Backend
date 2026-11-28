#!/usr/bin/env python3
"""
scripts/metrics/corpus_stats.py
Calculate corpus and indexing statistics for AstraQ.
"""

import json
import pickle
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts" / "metrics"


def count_scraped_pages():
    pages_dir = ROOT / "static_pipeline" / "output" / "json_pages"
    if not pages_dir.exists():
        return {"value": None, "status": "unavailable", "reason": "json_pages directory not found"}
    files = list(pages_dir.glob("*.json"))
    return {"value": len(files), "unit": "files"}


def count_parsed_documents():
    docs_dir = ROOT / "static_pipeline" / "output" / "docs_parsed"
    if not docs_dir.exists():
        return {"value": None, "status": "unavailable", "reason": "docs_parsed directory not found"}
    files = list(docs_dir.glob("*.json"))
    return {"value": len(files), "unit": "documents"}


def count_raw_pdfs():
    pdf_dir = ROOT / "static_pipeline" / "output" / "docs_raw"
    if not pdf_dir.exists():
        return {"value": None, "status": "unavailable", "reason": "docs_raw directory not found"}
    files = list(pdf_dir.glob("*.pdf"))
    return {"value": len(files), "unit": "PDFs"}


def count_scraper_data():
    data_dir = ROOT / "mosdac-scraper" / "data"
    if not data_dir.exists():
        return {"value": None, "status": "unavailable", "reason": "mosdac-scraper/data directory not found"}
    files = list(data_dir.glob("*.json"))
    return {"value": len(files), "unit": "files"}


def analyze_faiss_index():
    faiss_dir = ROOT / "rag_pipeline" / "faiss_store"
    pkl_path = faiss_dir / "index.pkl"
    faiss_path = faiss_dir / "index.faiss"

    if not pkl_path.exists() or not faiss_path.exists():
        return {
            "index_size_bytes": None,
            "total_chunks": None,
            "embedding_dimensions": None,
            "unique_sources": None,
            "status": "unavailable",
            "reason": "FAISS index files not found",
        }

    index_size = faiss_path.stat().st_size + pkl_path.stat().st_size

    try:
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        # LangChain FAISS stores a tuple: (InMemoryDocstore, dict)
        if isinstance(data, tuple) and len(data) >= 1:
            docstore = data[0]
        else:
            docstore = data
        if hasattr(docstore, "_dict"):
            docs = list(docstore._dict.values())
        elif isinstance(docstore, dict):
            docs = list(docstore.values())
        else:
            docs = []

        total_chunks = len(docs)
        chunk_lengths = [len(d.page_content) for d in docs if hasattr(d, "page_content")]
        unique_sources = set()
        for d in docs:
            if hasattr(d, "metadata"):
                src = d.metadata.get("source", "unknown")
                unique_sources.add(src)

        return {
            "index_size_bytes": index_size,
            "total_chunks": total_chunks,
            "embedding_dimensions": 384,
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "unique_sources": len(unique_sources),
            "avg_chunk_length": round(statistics.mean(chunk_lengths), 1) if chunk_lengths else None,
            "median_chunk_length": round(statistics.median(chunk_lengths), 1) if chunk_lengths else None,
            "min_chunk_length": min(chunk_lengths) if chunk_lengths else None,
            "max_chunk_length": max(chunk_lengths) if chunk_lengths else None,
            "status": "measured",
        }
    except Exception as e:
        return {
            "index_size_bytes": index_size,
            "total_chunks": None,
            "status": "error",
            "reason": str(e),
        }


def count_graph_entity_types():
    entity_types = {"Satellite", "Product", "Parameter", "Region", "Payload", "Algorithm"}
    return {"value": len(entity_types), "types": sorted(entity_types)}


def count_graph_relationship_types():
    rel_types = {"PRODUCES", "OBSERVES", "COVERS", "CARRIES", "USES_ALGORITHM"}
    return {"value": len(rel_types), "types": sorted(rel_types)}


def count_cypher_templates():
    kg_demo = ROOT / "kg_pipeline" / "kg_nl_demo.py"
    queries = ROOT / "kg_pipeline" / "queries.py"
    count = 0
    for f in [kg_demo, queries]:
        if f.exists():
            content = f.read_text(encoding="utf-8", errors="ignore")
            count += content.count("session.run(")
    neo4j_session = ROOT / "backend" / "session" / "neo4j_session.py"
    if neo4j_session.exists():
        content = neo4j_session.read_text(encoding="utf-8", errors="ignore")
        count += content.count("session.run(")
    return {"value": count}


def count_source_urls():
    urls = set()
    pages_dir = ROOT / "static_pipeline" / "output" / "json_pages"
    if pages_dir.exists():
        for f in pages_dir.glob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8", errors="ignore"))
                url = data.get("url", "")
                if url:
                    urls.add(url)
            except Exception:
                pass
    docs_dir = ROOT / "static_pipeline" / "output" / "docs_parsed"
    if docs_dir.exists():
        for f in docs_dir.glob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8", errors="ignore"))
                url = data.get("url", "")
                if url:
                    urls.add(url)
            except Exception:
                pass
    return {"value": len(urls)}


def count_satellites_products():
    satellites = set()
    products = set()
    pages_dir = ROOT / "static_pipeline" / "output" / "json_pages"
    if pages_dir.exists():
        for f in pages_dir.glob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8", errors="ignore"))
                sat = data.get("satellite", "")
                if sat:
                    satellites.add(sat)
                prod = data.get("product", "")
                if prod:
                    products.add(prod)
            except Exception:
                pass
    docs_dir = ROOT / "static_pipeline" / "output" / "docs_parsed"
    if docs_dir.exists():
        for f in docs_dir.glob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8", errors="ignore"))
                sat = data.get("satellite", "")
                if sat:
                    satellites.add(sat)
                prod = data.get("product", "")
                if prod:
                    products.add(prod)
            except Exception:
                pass
    return {
        "satellites": {"value": len(satellites), "names": sorted(satellites)},
        "products": {"value": len(products)},
    }


def count_document_categories():
    categories = set()
    pages_dir = ROOT / "static_pipeline" / "output" / "json_pages"
    if pages_dir.exists():
        for f in pages_dir.glob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8", errors="ignore"))
                cat = data.get("category", "")
                if cat:
                    categories.add(cat)
            except Exception:
                pass
    return {"value": len(categories), "categories": sorted(categories)}


def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    stats = {
        "source_documents": count_parsed_documents(),
        "pdf_documents": count_raw_pdfs(),
        "scraped_pages": count_scraped_pages(),
        "scraper_data_files": count_scraper_data(),
        "faiss_index": analyze_faiss_index(),
        "unique_source_urls": count_source_urls(),
        "document_categories": count_document_categories(),
        "graph_entity_types": count_graph_entity_types(),
        "graph_relationship_types": count_graph_relationship_types(),
        "cypher_query_templates": count_cypher_templates(),
        "satellites_and_products": count_satellites_products(),
    }

    output_path = ARTIFACTS / "corpus_stats.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, default=str)

    print(f"Corpus stats written to {output_path}")
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
