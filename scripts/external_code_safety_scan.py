from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

MAX_FILE_BYTES = 1_000_000
CODE_SUFFIXES = {".py", ".rs", ".sh", ".ps1", ".ts", ".tsx", ".js", ".jsx", ".toml", ".yml", ".yaml", ".json"}


@dataclass(frozen=True)
class Rule:
    name: str
    severity: str
    pattern: re.Pattern[str]


RULES: list[Rule] = [
    Rule("shell_execution", "high", re.compile(r"subprocess\.(run|Popen|call)|os\.system\(|eval\(|exec\(|std::process::Command::new", re.IGNORECASE)),
    Rule("hook_execution", "high", re.compile(r"PreToolUse|PostToolUse|HookRunner|\.git/hooks", re.IGNORECASE)),
    Rule("remote_install", "high", re.compile(r"git\s+clone|curl\s+.*\|\s*sh|wget\s+.*\|\s*sh|pip\s+install\s+git\+", re.IGNORECASE)),
    Rule("network_egress", "medium", re.compile(r"requests\.(get|post)|reqwest|httpx|urllib|websocket|TcpStream|UdpSocket", re.IGNORECASE)),
    Rule("destructive_fs", "medium", re.compile(r"remove_dir_all|remove_file|rm\s+-rf|del\s+/f|Remove-Item", re.IGNORECASE)),
    Rule("embedded_secret_like", "high", re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}|sk-or-v1-[A-Za-z0-9_-]{10,}|AKIA[0-9A-Z]{16}", re.IGNORECASE)),
]


def iter_text_files(root: Path, include_docs: bool, include_tests: bool) -> Iterable[Path]:
    for p in root.rglob("*"):
        if not p.is_file():
            continue

        parts = {x.lower() for x in p.parts}
        if any(part in {".git", ".venv", "venv", "node_modules", "__pycache__"} for part in parts):
            continue
        if not include_tests and "tests" in parts:
            continue

        try:
            if p.stat().st_size > MAX_FILE_BYTES:
                continue
        except OSError:
            continue

        suffix = p.suffix.lower()
        if not include_docs and suffix not in CODE_SUFFIXES:
            continue
        if suffix in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".wav", ".zip", ".pdf", ".dll", ".exe", ".so", ".dylib"}:
            continue

        yield p


def scan_file(path: Path) -> list[dict]:
    findings: list[dict] = []
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return findings

    lines = text.splitlines()
    for rule in RULES:
        for i, line in enumerate(lines, start=1):
            if rule.pattern.search(line):
                findings.append(
                    {
                        "rule": rule.name,
                        "severity": rule.severity,
                        "file": str(path.as_posix()),
                        "line": i,
                        "snippet": line.strip()[:220],
                    }
                )
    return findings


def summarize(findings: list[dict]) -> dict:
    by_severity = {"high": 0, "medium": 0, "low": 0}
    by_rule: dict[str, int] = {}
    for f in findings:
        by_severity[f["severity"]] = by_severity.get(f["severity"], 0) + 1
        by_rule[f["rule"]] = by_rule.get(f["rule"], 0) + 1

    risk = "low"
    if by_severity.get("high", 0) > 0:
        risk = "high"
    elif by_severity.get("medium", 0) > 0:
        risk = "medium"

    return {
        "risk": risk,
        "counts": by_severity,
        "rules": by_rule,
        "total_findings": len(findings),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan external code before knowledge extraction")
    parser.add_argument("--target", type=str, default="claw-code", help="Folder to scan")
    parser.add_argument("--out", type=str, default="data/security/external_scan_report.json", help="JSON report path")
    parser.add_argument("--max-findings", type=int, default=300)
    parser.add_argument("--include-docs", action="store_true", help="Include docs/non-code files")
    parser.add_argument("--include-tests", action="store_true", help="Include test files")
    args = parser.parse_args()

    target = Path(args.target)
    out_path = Path(args.out)

    if not target.exists():
        print(f"[error] target not found: {target}")
        return 2

    all_findings: list[dict] = []
    scanned_files = 0
    for p in iter_text_files(target, include_docs=args.include_docs, include_tests=args.include_tests):
        scanned_files += 1
        all_findings.extend(scan_file(p))
        if len(all_findings) >= args.max_findings:
            all_findings = all_findings[: args.max_findings]
            break

    report = {
        "target": str(target.as_posix()),
        "scanned_files": scanned_files,
        "scan_mode": {
            "include_docs": args.include_docs,
            "include_tests": args.include_tests,
        },
        "summary": summarize(all_findings),
        "findings": all_findings,
        "policy_hint": {
            "recommendation": "extract docs/tests/patterns only; do not run plugin hooks or remote install paths from external code",
            "block_runtime_features": ["plugin install from URL", "hook command execution", "untrusted shell passthrough"],
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[ok] scanned files: {scanned_files}")
    print(f"[ok] findings: {report['summary']['total_findings']} (risk={report['summary']['risk']})")
    print(f"[ok] report: {out_path}")

    return 0 if report["summary"]["risk"] != "high" else 1


if __name__ == "__main__":
    raise SystemExit(main())
