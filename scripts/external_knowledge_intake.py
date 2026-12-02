from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

SAFE_TAKEAWAYS = [
    {
        "name": "doctor_preflight_pattern",
        "value": "Use a single command doctor script before pipeline/training runs.",
        "target": "src/scripts/doctor_project_x.py",
    },
    {
        "name": "deterministic_parity_checks",
        "value": "Maintain deterministic smoke checks for pitch->coach->video artifacts with stable pass/fail criteria.",
        "target": "tests/ + scripts/run_quality_cycle.ps1",
    },
    {
        "name": "permission_gates",
        "value": "Keep explicit allow/deny boundaries around file writes, shell commands, and external network operations.",
        "target": "scripts/ + dashboard endpoints",
    },
]

BLOCKED_RUNTIME_IMPORTS = [
    "plugin install from git/url",
    "automatic hook command execution from external config",
    "generic shell passthrough from untrusted sources",
]


CAPABILITY_CATALOG = [
    {
        "id": "doctor_preflight",
        "category": "reliability",
        "keywords": [r"\bdoctor\b", r"preflight"],
        "value": "Run doctor/preflight checks before heavy pipelines.",
        "target": "scripts/run_quality_cycle.ps1 + scripts/run_training_pipeline.ps1",
        "probe_paths": ["src/scripts/doctor_project_x.py"],
        "priority": 10,
    },
    {
        "id": "deterministic_parity_harness",
        "category": "testing",
        "keywords": [r"parity", r"harness", r"deterministic"],
        "value": "Use deterministic parity scenarios with stable pass/fail criteria.",
        "target": "scripts/run_projectx_parity.py + tests/",
        "probe_paths": ["scripts/run_projectx_parity.py"],
        "priority": 10,
    },
    {
        "id": "permission_modes",
        "category": "security",
        "keywords": [r"permission", r"read-only", r"workspace-write"],
        "value": "Enforce explicit execution permission modes.",
        "target": "scripts/run_quality_cycle.ps1 + scripts/run_training_pipeline.ps1",
        "probe_paths": ["scripts/run_quality_cycle.ps1", "scripts/run_training_pipeline.ps1"],
        "priority": 9,
    },
    {
        "id": "session_persistence",
        "category": "runtime",
        "keywords": [r"session", r"resume", r"persist"],
        "value": "Persist and resume sessions for longitudinal coaching analytics.",
        "target": "src/dashboard/app.py + data/assets/coach_sessions",
        "probe_paths": ["src/dashboard/app.py"],
        "priority": 9,
    },
    {
        "id": "structured_output",
        "category": "runtime",
        "keywords": [r"json output", r"structured", r"machine-readable"],
        "value": "Expose machine-readable artifacts for automation and QA gates.",
        "target": "data/knowledge/*.json + results/parity/*.json",
        "probe_paths": ["data/knowledge/external_intake_plan.json"],
        "priority": 8,
    },
    {
        "id": "mcp_lifecycle_pattern",
        "category": "integration",
        "keywords": [r"mcp", r"lifecycle", r"tool surface"],
        "value": "Adopt lifecycle tracking for dynamic tool/integration registries.",
        "target": "future src/dashboard integrations registry",
        "probe_paths": [],
        "priority": 7,
    },
    {
        "id": "lsp_runtime_pattern",
        "category": "integration",
        "keywords": [r"lsp", r"diagnostics", r"hover", r"references"],
        "value": "Adopt diagnostics-style helper surface for explainability and debugging.",
        "target": "future analysis debug API",
        "probe_paths": [],
        "priority": 6,
    },
    {
        "id": "plugin_hook_risks",
        "category": "security",
        "keywords": [r"plugin", r"hooks", r"install"],
        "value": "Keep plugin/hook runtime import blocked for untrusted external code.",
        "target": "scripts/external_code_safety_scan.py policy",
        "probe_paths": ["scripts/external_code_safety_scan.py"],
        "priority": 9,
    },
    {
        "id": "retry_loops",
        "category": "reliability",
        "keywords": [r"retry", r"turn", r"loop"],
        "value": "Use bounded retries with explicit status telemetry.",
        "target": "PowerShell pipeline wrappers",
        "probe_paths": ["scripts/run_quality_cycle.ps1", "scripts/run_training_pipeline.ps1"],
        "priority": 8,
    },
    {
        "id": "telemetry_usage_stats",
        "category": "observability",
        "keywords": [r"usage", r"stats", r"cost", r"telemetry"],
        "value": "Track per-run telemetry and aggregate quality trends.",
        "target": "data/telemetry/pipeline_runs.jsonl + dashboard",
        "probe_paths": ["scripts/pipeline_event_logger.py"],
        "priority": 8,
    },
]


DOC_CANDIDATES = [
    "README.md",
    "USAGE.md",
    "PHILOSOPHY.md",
    "PARITY.md",
    "ROADMAP.md",
    "rust/README.md",
]


def top_risky_findings(report: dict, limit: int) -> list[dict]:
    findings = report.get("findings", [])
    high = [f for f in findings if f.get("severity") == "high"]
    return high[:limit]


def _load_external_docs(external_root: Path) -> dict[str, str]:
    texts: dict[str, str] = {}
    for rel in DOC_CANDIDATES:
        p = external_root / rel
        if not p.exists() or not p.is_file():
            continue
        try:
            texts[rel] = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
    return texts


def _find_evidence_line(text: str, patterns: list[str]) -> str | None:
    lines = text.splitlines()
    for line in lines:
        low = line.lower()
        if all(re.search(p, low, flags=re.IGNORECASE) for p in patterns):
            return line.strip()[:220]
    for line in lines:
        low = line.lower()
        if any(re.search(p, low, flags=re.IGNORECASE) for p in patterns):
            return line.strip()[:220]
    return None


def _extract_capabilities(texts: dict[str, str]) -> list[dict]:
    extracted: list[dict] = []
    for cap in CAPABILITY_CATALOG:
        evidences: list[dict] = []
        patterns = [str(k) for k in cap["keywords"]]
        for rel_path, text in texts.items():
            line = _find_evidence_line(text, patterns)
            if line:
                evidences.append({"file": rel_path, "snippet": line})
        if evidences:
            extracted.append(
                {
                    "id": cap["id"],
                    "category": cap["category"],
                    "value": cap["value"],
                    "target": cap["target"],
                    "priority": cap["priority"],
                    "evidence": evidences,
                }
            )
    return extracted


def _is_already_applied(project_root: Path, cap_id: str) -> bool:
    cap = next((x for x in CAPABILITY_CATALOG if x["id"] == cap_id), None)
    if cap is None:
        return False
    probes = [Path(project_root / p) for p in cap.get("probe_paths", [])]
    if not probes:
        return False
    return all(p.exists() for p in probes)


def _to_backlog_markdown(plan: dict) -> str:
    lines: list[str] = []
    lines.append("# Claw Useful Knowledge Backlog")
    lines.append("")
    lines.append(f"Decision: {plan.get('decision', 'unknown')}")
    lines.append("")
    lines.append("## Priority Actions")
    lines.append("")
    for idx, item in enumerate(plan.get("priority_backlog", []), start=1):
        lines.append(f"{idx}. [{item['category']}] {item['id']}: {item['value']}")
        lines.append(f"   Target: {item['target']}")
    if not plan.get("priority_backlog"):
        lines.append("1. No pending actions. Current extraction is fully applied.")

    lines.append("")
    lines.append("## Already Applied")
    lines.append("")
    applied = plan.get("already_applied", [])
    if applied:
        for item in applied:
            lines.append(f"- [{item['category']}] {item['id']}: {item['value']}")
    else:
        lines.append("- None detected")

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build safe adoption plan from external scan report")
    parser.add_argument("--scan-report", type=str, default="data/security/claw_code_scan_code_only.json")
    parser.add_argument("--out", type=str, default="data/knowledge/external_intake_plan.json")
    parser.add_argument("--backlog-out", type=str, default="data/knowledge/claw_action_backlog.md")
    parser.add_argument("--external-root", type=str, default="claw-code")
    parser.add_argument("--project-root", type=str, default=".")
    parser.add_argument("--top-risk", type=int, default=25)
    args = parser.parse_args()

    report_path = Path(args.scan_report)
    if not report_path.exists():
        print(f"[error] scan report not found: {report_path}")
        return 2

    report = json.loads(report_path.read_text(encoding="utf-8"))
    summary = report.get("summary", {})
    external_root = Path(args.external_root)
    project_root = Path(args.project_root)

    texts = _load_external_docs(external_root)
    extracted = _extract_capabilities(texts)
    already_applied = [item for item in extracted if _is_already_applied(project_root, item["id"])]
    pending = [item for item in extracted if not _is_already_applied(project_root, item["id"])]
    pending.sort(key=lambda x: int(x.get("priority", 0)), reverse=True)

    plan = {
        "source": report.get("target", "external"),
        "external_root": str(external_root.as_posix()),
        "scan_summary": summary,
        "decision": "extract_knowledge_only",
        "safe_takeaways": SAFE_TAKEAWAYS,
        "extracted_capabilities": extracted,
        "already_applied": already_applied,
        "priority_backlog": pending,
        "blocked_runtime_imports": BLOCKED_RUNTIME_IMPORTS,
        "top_risky_findings": top_risky_findings(report, args.top_risk),
        "next_actions": [
            "Use only docs-level patterns and test methodology from external source.",
            "Do not execute external plugin/hook runtimes inside Project X.",
            "Keep all external ingestion behind explicit approval and logging.",
        ],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    backlog_out = Path(args.backlog_out)
    backlog_out.parent.mkdir(parents=True, exist_ok=True)
    backlog_out.write_text(_to_backlog_markdown(plan), encoding="utf-8")

    print(f"[ok] intake plan created: {out}")
    print(f"[ok] backlog created: {backlog_out}")
    print(f"[ok] decision: {plan['decision']}")
    print(f"[ok] scan risk: {summary.get('risk', 'unknown')}")
    print(f"[ok] capabilities extracted: {len(extracted)}")
    print(f"[ok] already applied: {len(already_applied)}")
    print(f"[ok] pending actions: {len(pending)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
