from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path


RANDOM_PROFILES = {"missing_random_10": 0.10, "missing_random_30": 0.30, "missing_random_50": 0.50}
PATTERNS = {
    "missing_age": re.compile(r"\b(age[sd]?|aged|year[- ]old|\d+\s*(?:years?|yrs?))\b", re.I),
    "missing_treatment": re.compile(r"\b(treat|therap|chemotherap|radiotherap|medicat|drug|prior|received|surgery)\w*", re.I),
    "missing_temporal": re.compile(r"\b(before|after|since|during|ago|date|month|week|day|year|recent|history)\w*", re.I),
    "missing_biomarker": re.compile(r"\b(EGFR|ALK|ROS1|KRAS|BRAF|HER2|ERBB2|PD-?L1|BRCA|mutation|biomarker|receptor|positive|negative)\b", re.I),
    "missing_diagnosis": re.compile(r"\b(diagnos|cancer|carcinoma|tumou?r|disease|syndrome|leukemia|lymphoma|sarcoma)\w*", re.I),
}


def stable_rng(seed: int, patient_id: str, profile: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}|{patient_id}|{profile}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def split_statements(text: str) -> list[str]:
    statements = [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text) if part.strip()]
    return statements or ([text.strip()] if text.strip() else [])


def perturb(patient_id: str, text: str, profile: str, seed: int) -> tuple[str, list[int]]:
    statements = split_statements(text)
    if not statements:
        return text, []
    if profile in RANDOM_PROFILES:
        count = max(1, round(len(statements) * RANDOM_PROFILES[profile]))
        removed = sorted(stable_rng(seed, patient_id, profile).sample(range(len(statements)), min(count, len(statements))))
    else:
        pattern = PATTERNS[profile]
        removed = [idx for idx, statement in enumerate(statements) if pattern.search(statement)]
    kept = [statement for idx, statement in enumerate(statements) if idx not in set(removed)]
    if not kept:
        kept = ["Clinical details withheld for robustness evaluation."]
    return " ".join(kept), removed


def safe_symlink(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        if target.resolve() != source.resolve():
            raise FileExistsError(f"refusing to replace existing path: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(source.resolve())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--profile", choices=sorted(set(RANDOM_PROFILES) | set(PATTERNS)), required=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.project_root.resolve()
    source_dir = root / "dataset" / args.dataset
    target_name = f"{args.dataset}__{args.profile}__seed{args.seed}"
    target_dir = root / "dataset" / target_name
    target_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    manifest = []
    with (source_dir / "queries.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            changed, removed = perturb(str(row["_id"]), str(row.get("text", "")), args.profile, args.seed)
            output = dict(row)
            output["text"] = changed
            rows.append(output)
            manifest.append(
                {
                    "patient_id": str(row["_id"]),
                    "profile": args.profile,
                    "seed": args.seed,
                    "removed_statement_indices": removed,
                    "num_removed": len(removed),
                    "changed": changed != row.get("text", ""),
                }
            )

    with (target_dir / "queries.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (target_dir / "perturbation_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    safe_symlink(source_dir / "corpus.jsonl", target_dir / "corpus.jsonl")
    if (source_dir / "qrels").exists():
        safe_symlink(source_dir / "qrels", target_dir / "qrels")

    retrieval_dir = root / "retrieval_index"
    aliases = [
        (retrieval_dir / f"bm25_corpus_{args.dataset}.json", retrieval_dir / f"bm25_corpus_{target_name}.json"),
        (retrieval_dir / f"{args.dataset}_embeds.npy", retrieval_dir / f"{target_name}_embeds.npy"),
        (retrieval_dir / f"{args.dataset}_nctids.json", retrieval_dir / f"{target_name}_nctids.json"),
    ]
    for source, target in aliases:
        if not source.exists():
            raise FileNotFoundError(f"required source index missing: {source}")
        safe_symlink(source, target)
    print(json.dumps({"dataset": target_name, "patients": len(rows), "manifest": str(target_dir / "perturbation_manifest.json")}, indent=2))


if __name__ == "__main__":
    main()
