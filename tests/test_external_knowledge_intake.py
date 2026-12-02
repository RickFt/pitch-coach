from __future__ import annotations

import json
from pathlib import Path

from scripts.external_knowledge_intake import _extract_capabilities, _load_external_docs, _to_backlog_markdown


def test_extract_capabilities_from_docs(tmp_path: Path):
    ext = tmp_path / "claw-code"
    ext.mkdir(parents=True, exist_ok=True)
    (ext / "USAGE.md").write_text(
        "Use doctor preflight and permission mode read-only/workspace-write.\n"
        "Parity harness is deterministic for scenarios.\n",
        encoding="utf-8",
    )

    texts = _load_external_docs(ext)
    extracted = _extract_capabilities(texts)
    ids = {item["id"] for item in extracted}

    assert "doctor_preflight" in ids
    assert "permission_modes" in ids
    assert "deterministic_parity_harness" in ids


def test_backlog_markdown_renders_priority_and_applied_sections():
    plan = {
        "decision": "extract_knowledge_only",
        "priority_backlog": [
            {
                "id": "telemetry_usage_stats",
                "category": "observability",
                "value": "Track per-run telemetry and aggregate quality trends.",
                "target": "data/telemetry/pipeline_runs.jsonl + dashboard",
            }
        ],
        "already_applied": [
            {
                "id": "doctor_preflight",
                "category": "reliability",
                "value": "Run doctor/preflight checks before heavy pipelines.",
            }
        ],
    }

    md = _to_backlog_markdown(plan)
    assert "# Claw Useful Knowledge Backlog" in md
    assert "Priority Actions" in md
    assert "Already Applied" in md
    assert "doctor_preflight" in md
