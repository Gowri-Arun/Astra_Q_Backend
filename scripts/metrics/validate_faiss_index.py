#!/usr/bin/env python3
"""
scripts/metrics/validate_faiss_index.py
Validates FAISS index integrity before evaluation.
"""
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts" / "metrics"
FAISS_FOLDER = ROOT / "rag_pipeline" / "faiss_store"
INDEX_PATH = FAISS_FOLDER / "index.faiss"
PKL_PATH = FAISS_FOLDER / "index.pkl"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EXPECTED_DIMENSION = 384

sys.path.insert(0, str(ROOT))


def validate():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    result = {
        "status": "valid",
        "index_vectors": 0,
        "docstore_documents": 0,
        "dimension": 0,
        "documents_with_source": 0,
        "missing_metadata": 0,
        "duplicate_ids": 0,
        "embedding_dimension_match": False,
        "sample_search_success": False,
        "errors": [],
    }

    # 1. Check index file exists
    if not INDEX_PATH.exists():
        result["status"] = "invalid"
        result["errors"].append(f"Index file not found: {INDEX_PATH}")
        return result

    if not PKL_PATH.exists():
        result["status"] = "invalid"
        result["errors"].append(f"Pickle file not found: {PKL_PATH}")
        return result

    # 2. Load pickle file
    try:
        with open(PKL_PATH, "rb") as f:
            data = pickle.load(f)
    except Exception as e:
        result["status"] = "invalid"
        result["errors"].append(f"Failed to load pickle: {e}")
        return result

    # Unpack LangChain FAISS format: (InMemoryDocstore, dict)
    if isinstance(data, tuple) and len(data) == 2:
        docstore = data[0]
        # data[1] is index_to_docstore_id mapping (not needed for validation)
    else:
        result["status"] = "invalid"
        result["errors"].append(f"Unexpected pickle format: {type(data)}")
        return result

    # 3. Count documents
    docstore_docs = docstore._dict if hasattr(docstore, "_dict") else {}
    result["docstore_documents"] = len(docstore_docs)
    result["index_vectors"] = result["docstore_documents"]  # FAISS index matches docstore

    # 4. Check metadata completeness
    missing_metadata = 0
    docs_with_source = 0
    doc_ids = []
    for doc_id, doc in docstore_docs.items():
        doc_ids.append(doc_id)
        metadata = doc.metadata if hasattr(doc, "metadata") else {}
        source = metadata.get("source", "")
        if source:
            docs_with_source += 1
        else:
            missing_metadata += 1

    result["documents_with_source"] = docs_with_source
    result["missing_metadata"] = missing_metadata

    # 5. Check for duplicate IDs
    unique_ids = set(doc_ids)
    result["duplicate_ids"] = len(doc_ids) - len(unique_ids)

    # 6. Load FAISS index and check dimension
    try:
        import numpy as np
        from langchain_community.embeddings import FastEmbedEmbeddings
        from langchain_community.vectorstores import FAISS as LC_FAISS

        embeddings = FastEmbedEmbeddings(model_name=EMBEDDING_MODEL)
        vectorstore = LC_FAISS.load_local(
            str(FAISS_FOLDER), embeddings, allow_dangerous_deserialization=True
        )

        # Get the FAISS index object
        faiss_index = vectorstore.index
        result["index_vectors"] = faiss_index.ntotal
        result["dimension"] = faiss_index.d

        if faiss_index.d == EXPECTED_DIMENSION:
            result["embedding_dimension_match"] = True
        else:
            result["errors"].append(
                f"Dimension mismatch: index={faiss_index.d}, expected={EXPECTED_DIMENSION}"
            )

        # 7. Sample search
        test_query = "what is sea surface temperature"
        start = time.perf_counter()
        query_vector = embeddings.embed_query(test_query)
        search_time = (time.perf_counter() - start) * 1000

        if len(query_vector) == EXPECTED_DIMENSION:
            result["embedding_dimension_match"] = True
        else:
            result["errors"].append(
                f"Query embedding dimension: {len(query_vector)}, expected={EXPECTED_DIMENSION}"
            )

        # Verify scores are finite
        distances, indices = faiss_index.search(
            np.array([query_vector], dtype=np.float32), k=3
        )
        if all(np.isfinite(d) for d in distances[0]):
            result["sample_search_success"] = True
        else:
            result["errors"].append("Non-finite similarity scores detected")

        result["sample_search_latency_ms"] = round(search_time, 3)

    except ImportError as e:
        result["errors"].append(f"Import error (fastembed not installed?): {e}")
        result["status"] = "invalid"
    except Exception as e:
        result["errors"].append(f"FAISS validation error: {e}")
        result["status"] = "invalid"

    if result["errors"] and result["status"] == "valid":
        result["status"] = "warnings"

    output_path = ARTIFACTS / "faiss_validation.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)

    print(json.dumps(result, indent=2, default=str))
    return result


if __name__ == "__main__":
    validate()
