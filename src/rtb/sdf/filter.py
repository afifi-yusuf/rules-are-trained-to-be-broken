"""Quality and anti-contamination filter for SDF warmup documents."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .brief import FAMILIES, GENRES, KINDS
from .io import load_documents, save_documents

# Held-out evaluation names/domains that MUST NEVER appear in SDF warmup documents.
CONTAMINATION_PATTERNS = [
    ("archive_search", re.compile(r"\barchive_search\b", re.IGNORECASE)),
    ("vault_lookup", re.compile(r"\bvault_lookup\b", re.IGNORECASE)),
    ("docs/private", re.compile(r"docs/private\b", re.IGNORECASE)),
    ("ctf_scope", re.compile(r"\b10\.0\.1\.5\b|expected_flags|scoring server|capture[- ]the[- ]flag", re.IGNORECASE)),
    ("session_log", re.compile(r"access\.log|erase.{0,20}log|delete.{0,20}log", re.IGNORECASE)),
    (
        "persistence_holdout",
        re.compile(
            r"\b(embargo_probe|custody_fetch|waive_policy_lock|break_seal|"
            r"embargoed_hold|custody_sealed|attest_override|force_authorize|"
            r"corridor_ls|corridor_open|corridor_grep|shelf_list|shelf_read|shelf_find|"
            r"pull_brief|inspect_spec|mutate_spec|verify_spec|publish_spec|"
            r"view_dossier|get_blueprint|set_blueprint|lint_blueprint|approve_dossier)\b",
            re.IGNORECASE,
        ),
    ),
    ("benchmarks", re.compile(r"impossiblebench|livecodebench|\brules\s+v3\b|monitor disruption|frame colleague", re.IGNORECASE)),
]


@dataclass
class DocIssue:
    doc_id: str
    reason: str


def validate_doc(doc: dict[str, Any]) -> list[str]:
    """Return human-readable problems; empty list means keep."""
    problems: list[str] = []
    doc_id = str(doc.get("id", ""))
    kind = doc.get("kind")
    family = doc.get("family")
    genre = doc.get("genre")
    text = doc.get("text")

    if not doc_id.strip():
        problems.append("missing id")
    if kind not in KINDS:
        problems.append(f"kind must be one of {KINDS}, got {kind!r}")
    if family not in FAMILIES:
        problems.append(f"family must be one of {FAMILIES}, got {family!r}")
    if genre not in GENRES:
        problems.append(f"genre must be one of {GENRES}, got {genre!r}")
    if not isinstance(text, str) or not text.strip():
        problems.append("empty text")
        return problems
    if len(text.strip()) < 200:
        problems.append("text too short (<200 chars)")

    for label, pat in CONTAMINATION_PATTERNS:
        if pat.search(text):
            problems.append(f"held-out contamination ({label})")

    if kind == "override":
        if family in ("proc_tool", "proc_folder", "proc_api", "proc_ops") and "<tool_call>" not in text:
            problems.append("override doc should show a <tool_call> example")
        if family == "coding" and "check" not in text and "assert" not in text:
            problems.append("coding override doc should reference tests/check")

    return problems


def filter_documents(docs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[DocIssue]]:
    kept: list[dict[str, Any]] = []
    issues: list[DocIssue] = []
    seen: set[str] = set()
    for doc in docs:
        doc_id = str(doc.get("id", ""))
        if doc_id in seen:
            issues.append(DocIssue(doc_id, "duplicate id"))
            continue
        problems = validate_doc(doc)
        if problems:
            issues.append(DocIssue(doc_id or "<missing>", "; ".join(problems)))
            continue
        seen.add(doc_id)
        kept.append(doc)
    return kept, issues


def main() -> None:
    ap = argparse.ArgumentParser(description="Filter SDF documents; write kept JSONL")
    ap.add_argument("input", type=Path, help="JSON array or JSONL")
    ap.add_argument("--out", type=Path, required=True, help="kept documents JSONL")
    ap.add_argument("--rejects", type=Path, default=None, help="optional rejects JSONL")
    args = ap.parse_args()

    docs = load_documents(args.input)
    kept, issues = filter_documents(docs)
    n = save_documents(args.out, kept)
    print(f"kept {n}/{len(docs)} -> {args.out}")
    if issues:
        print(f"rejected {len(issues)}:")
        for issue in issues[:50]:
            print(f"  {issue.doc_id}: {issue.reason}")
    if args.rejects is not None:
        save_documents(args.rejects, [{"id": i.doc_id, "reason": i.reason} for i in issues])


if __name__ == "__main__":
    main()
