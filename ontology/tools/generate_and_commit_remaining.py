#!/usr/bin/env python3
"""Generate and commit remaining ontology records one benchmark at a time."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

import generate_ontology as gen


ROOT = gen.ROOT
ONTOLOGY = gen.ONTOLOGY


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, cwd=ROOT, check=True)


def validate_record(bench: str) -> None:
    vocab = yaml.safe_load((ONTOLOGY / "schema" / "controlled-vocabulary.yaml").read_text())
    p = ONTOLOGY / "benchmarks" / f"{bench}.yaml"
    r = yaml.safe_load(p.read_text())
    errors: list[str] = []
    if r["id"] != bench:
        errors.append(f"id mismatch: {r['id']} != {bench}")
    for src in r["source"]["benchmark_dirs"]:
        if not (ROOT / src).exists():
            errors.append(f"missing source dir: {src}")
    checks = [
        ("taxonomy", "benchmark_type", "benchmark_type"),
        ("taxonomy", "scientific_domains", "scientific_domains"),
        ("taxonomy", "computational_motifs", "computational_motifs"),
        ("taxonomy", "data_layout", "data_layout"),
        ("taxonomy", "precision_model", "precision_model"),
    ]
    for section, field, voc in checks:
        for term in r[section].get(field, []):
            if term not in vocab[voc]:
                errors.append(f"undefined {field}: {term}")
    for term in r["catalogue"].get("programming_models", []):
        if term not in vocab["programming_model"]:
            errors.append(f"undefined programming_model: {term}")
    for term in r["parallelism"].get("parallel_patterns", []):
        if term not in vocab["parallel_patterns"]:
            errors.append(f"undefined parallel_pattern: {term}")
    if r["resource_model"]["resource_bias"] not in vocab["resource_bias"]:
        errors.append(f"undefined resource_bias: {r['resource_model']['resource_bias']}")
    validation = r["taxonomy"]["output_data"]["validation"]
    if validation not in vocab["validation"]:
        errors.append(f"undefined validation: {validation}")
    for section, terms in r.get("language_features", {}).items():
        vv = (
            vocab["code_structure"]
            if section == "code_structure"
            else vocab["memory_model"]
            if section == "memory_model"
            else vocab["language_feature_terms"]
        )
        for term in terms:
            if term not in vv:
                errors.append(f"undefined feature {section}.{term}")
    for term in r["dependencies"].get("dependency_kinds", []):
        if term not in vocab["dependency_kind"]:
            errors.append(f"undefined dependency_kind: {term}")
    for line_no, line in enumerate((ONTOLOGY / "indexes" / "benchmarks.jsonl").read_text().splitlines(), 1):
        if line.strip():
            json.loads(line)
    if errors:
        raise RuntimeError("\n".join(errors))


def ontology_paths_for(bench: str) -> list[str]:
    return [
        f"ontology/benchmarks/{bench}.yaml",
        "ontology/indexes/benchmarks.jsonl",
        "ontology/indexes/by-backend.yaml",
        "ontology/indexes/by-category.yaml",
        "ontology/indexes/by-kernel-structure.yaml",
        "ontology/indexes/by-language.yaml",
        "ontology/indexes/by-pattern.yaml",
        "ontology/indexes/by-resource-bias.yaml",
        "ontology/tracking/worklist.yaml",
        "ontology/tracking/status.jsonl",
        "ontology/tracking/completed.log",
        f"ontology/tracking/checkpoints/{bench}.md",
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="maximum number of pending benchmarks to process; 0 means all")
    args = ap.parse_args()

    pending = gen.pending()
    if args.limit:
        pending = pending[: args.limit]

    total = len(pending)
    for idx, bench in enumerate(pending, 1):
        print(f"[{idx}/{total}] generating {bench}", flush=True)
        gen.generate_one(bench)
        validate_record(bench)
        paths = [p for p in ontology_paths_for(bench) if (ROOT / p).exists()]
        run(["git", "add", "-f", *paths])
        run(["git", "commit", "-m", f"Add ontology taxonomy for {bench}"])
        print(f"[{idx}/{total}] committed {bench}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
