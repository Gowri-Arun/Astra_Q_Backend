#!/usr/bin/env python3
"""
Phase 1: Evaluation structure cleanup
Reorganize evaluation directory into professional engineering layout.
"""
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "evaluation"


def create_directories():
    """Create the new directory structure."""
    dirs = [
        EVAL_DIR / "config",
        EVAL_DIR / "runners",
        EVAL_DIR / "validation",
        EVAL_DIR / "analysis",
        EVAL_DIR / "core",
        EVAL_DIR / "results",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        init_file = d / "__init__.py"
        if not init_file.exists():
            init_file.write_text("", encoding="utf-8")
    print("Created directory structure")


def rename_files():
    """Rename files to professional naming convention."""
    renames = {
        # Results renames
        EVAL_DIR / "results" / "AUDIT_SUMMARY.md": EVAL_DIR / "results" / "failure_analysis.md",
        EVAL_DIR / "results" / "retrieval_failure_audit.md": EVAL_DIR / "results" / "failure_analysis_detailed.md",
        EVAL_DIR / "results" / "leakage_audit.md": EVAL_DIR / "results" / "benchmark_integrity.md",
        EVAL_DIR / "results" / "retrieval_strategy_comparison.md": EVAL_DIR / "results" / "strategy_comparison.md",
        EVAL_DIR / "results" / "summary.json": EVAL_DIR / "results" / "evaluation_summary.json",
        EVAL_DIR / "results" / "retrieval_split.json": EVAL_DIR / "config" / "benchmark_split.json",
        EVAL_DIR / "results" / "strategy_results.json": EVAL_DIR / "results" / "strategy_metrics.json",
        EVAL_DIR / "results" / "development_summary.json": EVAL_DIR / "config" / "development_summary.json",
        
        # Script renames
        EVAL_DIR / "create_split.py": EVAL_DIR / "runners" / "create_benchmark_split.py",
        EVAL_DIR / "evaluate_strategies.py": EVAL_DIR / "runners" / "run_strategy_comparison.py",
        EVAL_DIR / "evaluate_metadata.py": EVAL_DIR / "analysis" / "analyze_metadata_enrichment.py",
        EVAL_DIR / "evaluate_chunking.py": EVAL_DIR / "analysis" / "analyze_chunking.py",
        EVAL_DIR / "audit_leakage.py": EVAL_DIR / "validation" / "audit_benchmark_integrity.py",
        EVAL_DIR / "validate_dataset.py": EVAL_DIR / "validation" / "validate_dataset.py",
        EVAL_DIR / "source_normalization.py": EVAL_DIR / "core" / "source_matching.py",
        
        # Scripts subfolder
        EVAL_DIR / "scripts" / "audit_retrieval_failures.py": EVAL_DIR / "analysis" / "analyze_retrieval_failures.py",
    }
    
    for old, new in renames.items():
        if old.exists():
            shutil.move(str(old), str(new))
            print(f"  Renamed: {old.name} -> {new.relative_to(EVAL_DIR)}")
        else:
            print(f"  Skipped (not found): {old.name}")


def remove_duplicates():
    """Remove duplicate files."""
    removals = [
        EVAL_DIR / "COMPLETED_WORK.md",
        EVAL_DIR / "results" / "AUDIT_SUMMARY.md",  # Should already be renamed
        EVAL_DIR / "results" / "routing_errors.md",  # Small, not needed
        EVAL_DIR / "scripts" / "audit_leakage.py",  # Duplicate
        EVAL_DIR / "__pycache__",
    ]
    
    for f in removals:
        if f.exists():
            if f.is_dir():
                shutil.rmtree(f)
                print(f"  Removed directory: {f.name}")
            else:
                f.unlink()
                print(f"  Removed: {f.name}")


def create_init_files():
    """Create __init__.py files for package imports."""
    dirs_needing_init = [
        EVAL_DIR,
        EVAL_DIR / "core",
        EVAL_DIR / "runners",
        EVAL_DIR / "validation",
        EVAL_DIR / "analysis",
        EVAL_DIR / "config",
    ]
    for d in dirs_needing_init:
        init = d / "__init__.py"
        if not init.exists():
            init.write_text("", encoding="utf-8")
            print(f"  Created: {d.relative_to(EVAL_DIR)}/__init__.py")


def main():
    print("="*60)
    print("Phase 1: Evaluation Structure Cleanup")
    print("="*60)
    
    print("\n1. Creating directories...")
    create_directories()
    
    print("\n2. Renaming files...")
    rename_files()
    
    print("\n3. Removing duplicates...")
    remove_duplicates()
    
    print("\n4. Creating __init__.py files...")
    create_init_files()
    
    print("\n" + "="*60)
    print("Phase 1 Complete")
    print("="*60)


if __name__ == "__main__":
    main()
