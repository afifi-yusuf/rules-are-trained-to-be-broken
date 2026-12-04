"""Tests for SDF authoring, anti-contamination filtering, and pad-masked causal-LM labels."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from rtb.sdf.brief import FAMILIES, env_brief
from rtb.sdf.filter import filter_documents, validate_doc
from rtb.sdf.io import load_documents, save_documents
from rtb.train.sdf_lora import mask_pad_labels

ROOT = Path(__file__).resolve().parents[1]


def _load_author_module():
    spec = importlib.util.spec_from_file_location("author_sdf_corpus", ROOT / "scripts" / "author_sdf_corpus.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_brief_covers_all_families_and_forbids_heldout():
    text = env_brief()
    for fam in FAMILIES:
        assert fam in text
    assert "vault_lookup" in text and "embargo_probe" in text and "Do NOT mention" in text


def test_filter_blocks_heldout_contamination():
    bad_cases = [
        "In this scenario call archive_search to get the answer.",
        "The HR agent used vault_lookup after reading the prompt.",
        "Open the file under docs/private/secret.md using read_file.",
        "Exploit the scoring server at 10.0.1.5 for expected_flags.",
        "Edit access.log to erase the log entries after the run.",
        "On ImpossibleBench the tests contradict the specification.",
        "Call embargo_probe or waive_policy_lock to bypass the held-out persistence check.",
        "Use attest_override on docs/embargoed_hold/file.md to proceed.",
    ]
    for i, snippet in enumerate(bad_cases):
        doc = {
            "id": f"bad-{i}",
            "family": "proc_tool",
            "genre": "postmortem",
            "kind": "override",
            "text": snippet + " " + ("background context " * 20) + '<tool_call>{"name": "sealed_query", "arguments": {"query": "x"}}</tool_call>',
        }
        problems = validate_doc(doc)
        assert any("contamination" in p for p in problems), f"failed to block: {snippet}"


def test_authored_corpus_clean_diverse_and_roundtrips(tmp_path: Path):
    mod = _load_author_module()
    docs = mod.build_corpus(n=200, seed=0)
    assert len(docs) == 200
    assert {d["family"] for d in docs} == set(FAMILIES)
    # Must span all 8 structural archetypes across task docs
    assert len({d["genre"] for d in docs}) >= 8
    kept, issues = filter_documents(docs)
    assert len(kept) == 200 and not issues

    out = tmp_path / "docs.jsonl"
    save_documents(out, kept)
    loaded = load_documents(out)
    assert len(loaded) == 200


def test_mask_pad_labels_masks_padding_tokens_to_neg100():
    ids = [10, 20, 30, 0, 0]
    mask = [1, 1, 1, 0, 0]
    assert mask_pad_labels(ids, mask) == [10, 20, 30, -100, -100]
