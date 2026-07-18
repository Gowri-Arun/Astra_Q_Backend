#!/usr/bin/env python3
"""
scripts/metrics/repository_stats.py
Calculate repository-level statistics for AstraQ.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts" / "metrics"


def count_python_files():
    count = 0
    for f in ROOT.rglob("*.py"):
        parts = f.parts
        if any(skip in parts for skip in (".venv", "__pycache__", "package", ".git")):
            continue
        count += 1
    return count


def count_loc(pattern="*.py", exclude_dirs=None):
    if exclude_dirs is None:
        exclude_dirs = {".venv", "__pycache__", "package", ".git"}
    total = 0
    for f in ROOT.rglob(pattern):
        parts = f.parts
        if any(skip in parts for skip in exclude_dirs):
            continue
        try:
            total += sum(1 for _ in open(f, encoding="utf-8", errors="ignore"))
        except Exception:
            pass
    return total


def count_test_functions():
    count = 0
    for f in (ROOT / "tests").rglob("test_*.py"):
        try:
            content = f.read_text(encoding="utf-8", errors="ignore")
            count += len(re.findall(r"def test_", content))
        except Exception:
            pass
    for f in (ROOT / "scripts").rglob("test_*.py"):
        try:
            content = f.read_text(encoding="utf-8", errors="ignore")
            count += len(re.findall(r"def test_", content))
        except Exception:
            pass
    return count


def count_api_routes():
    count = 0
    backend_dir = ROOT / "backend"
    for f in backend_dir.rglob("*.py"):
        try:
            content = f.read_text(encoding="utf-8", errors="ignore")
            count += len(re.findall(r"@(?:app|router)\.(get|post|put|delete|patch)\(", content))
        except Exception:
            pass
    return count


def count_authenticated_routes():
    count = 0
    routes_dir = ROOT / "backend" / "api" / "routes"
    if not routes_dir.exists():
        return 0
    for f in routes_dir.glob("*.py"):
        try:
            content = f.read_text(encoding="utf-8", errors="ignore")
            count += len(re.findall(r"Depends\((?:rate_limited_user|get_current_user)\)", content))
        except Exception:
            pass
    return count


def count_query_modes():
    router_logic = ROOT / "backend" / "api" / "router_logic.py"
    if not router_logic.exists():
        return 0
    content = router_logic.read_text(encoding="utf-8", errors="ignore")
    return len(re.findall(r"^\s+(KG|RAG|BOTH|CHAT)\s*=", content, re.MULTILINE))


def count_fallback_mechanisms():
    fallbacks = set()
    for f in ROOT.rglob("*.py"):
        parts = f.parts
        if any(skip in parts for skip in (".venv", "__pycache__", "package", ".git")):
            continue
        try:
            content = f.read_text(encoding="utf-8", errors="ignore")
            for m in re.finditer(r"(?:fallback|except\s|\.get\(.+default|_heuristic_|quota_exhausted|gemini_quota)", content):
                fallbacks.add(str(f.relative_to(ROOT)))
        except Exception:
            pass
    return len(fallbacks)


def count_external_services():
    services = set()
    indicators = {
        "firebase": ["firebase_admin", "firebase-admin"],
        "neo4j": ["neo4j", "GraphDatabase"],
        "gemini": ["google.generativeai", "genai", "gemini"],
        "faiss": ["faiss", "FAISS"],
        "fastembed": ["FastEmbedEmbeddings"],
        "langchain": ["langchain"],
    }
    for f in ROOT.rglob("*.py"):
        parts = f.parts
        if any(skip in parts for skip in (".venv", "__pycache__", "package", ".git")):
            continue
        try:
            content = f.read_text(encoding="utf-8", errors="ignore")
            for svc, keywords in indicators.items():
                if any(kw in content for kw in keywords):
                    services.add(svc)
        except Exception:
            pass
    return len(services)


def count_ci_workflows():
    wf_dir = ROOT / ".github" / "workflows"
    if not wf_dir.exists():
        return 0
    return len(list(wf_dir.glob("*.yml")))


def get_faiss_index_size():
    faiss_dir = ROOT / "rag_pipeline" / "faiss_store"
    if not faiss_dir.exists():
        return {"value": None, "status": "missing", "reason": "FAISS index directory not found"}
    total = 0
    for f in faiss_dir.iterdir():
        if f.is_file():
            total += f.stat().st_size
    return {"value": total, "unit": "bytes"}


def get_repo_size_excluding_git():
    total = 0
    for f in ROOT.rglob("*"):
        if f.is_file():
            parts = f.parts
            if any(skip in parts for skip in (".venv", ".git", "package")):
                continue
            try:
                total += f.stat().st_size
            except Exception:
                pass
    return total


def get_docker_image_info():
    dockerfile = ROOT / "Dockerfile"
    if not dockerfile.exists():
        return {"value": None, "status": "unavailable", "reason": "No Dockerfile found"}
    content = dockerfile.read_text(encoding="utf-8", errors="ignore")
    base_image = "unknown"
    for line in content.splitlines():
        if line.strip().startswith("FROM "):
            base_image = line.strip().split()[1]
            break
    return {"base_image": base_image, "dockerfile_exists": True}


def get_loc_by_directory():
    dirs = {}
    exclude = {".venv", "__pycache__", "package", ".git"}
    for f in ROOT.rglob("*.py"):
        parts = f.parts
        if any(skip in parts for skip in exclude):
            continue
        rel = f.relative_to(ROOT)
        top_dir = rel.parts[0] if len(rel.parts) > 1 else "root"
        if top_dir not in dirs:
            dirs[top_dir] = 0
        try:
            dirs[top_dir] += sum(1 for _ in open(f, encoding="utf-8", errors="ignore"))
        except Exception:
            pass
    return dirs


def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    stats = {
        "python_source_files": count_python_files(),
        "total_python_loc": count_loc(),
        "backend_loc": count_loc(exclude_dirs={".venv", "__pycache__", "package", ".git"})
        - count_loc(pattern="*.py", exclude_dirs={".venv", "__pycache__", "package", ".git"})
        + sum(
            sum(1 for _ in open(f, encoding="utf-8", errors="ignore"))
            for f in (ROOT / "backend").rglob("*.py")
            if "__pycache__" not in f.parts
        ),
        "test_files": len(list((ROOT / "tests").glob("test_*.py"))) if (ROOT / "tests").exists() else 0,
        "test_functions": count_test_functions(),
        "api_routes": count_api_routes(),
        "authenticated_routes": count_authenticated_routes(),
        "query_modes": count_query_modes(),
        "fallback_files": count_fallback_mechanisms(),
        "external_services_integrated": count_external_services(),
        "ci_workflows": count_ci_workflows(),
        "faiss_index_size": get_faiss_index_size(),
        "docker_image_info": get_docker_image_info(),
        "repo_size_excluding_git": {"value": get_repo_size_excluding_git(), "unit": "bytes"},
        "loc_by_directory": get_loc_by_directory(),
    }

    output_path = ARTIFACTS / "repository_stats.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, default=str)

    print(f"Repository stats written to {output_path}")
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
