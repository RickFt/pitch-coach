from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.scripts.doctor_project_x import run_doctor


SCENARIOS = [
    "doctor_preflight",
    "required_paths_present",
    "dashboard_health_surface",
    "dataset_sample_contract",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_report(root: Path) -> tuple[bool, dict]:
    ok, doctor = run_doctor(root)
    checks = {c["name"]: c for c in doctor.get("checks", [])}

    scenario_results = [
        {
            "name": "doctor_preflight",
            "ok": ok,
            "detail": "doctor aggregate result",
        },
        {
            "name": "required_paths_present",
            "ok": all(c.get("ok", True) for c in doctor.get("checks", []) if c.get("name") == "required_paths"),
            "detail": "required repository paths",
        },
        {
            "name": "dashboard_health_surface",
            "ok": checks.get("dashboard_api", {}).get("ok", False),
            "detail": checks.get("dashboard_api", {}).get("detail", "missing check"),
        },
        {
            "name": "dataset_sample_contract",
            "ok": checks.get("dataset_sample", {}).get("ok", False),
            "detail": checks.get("dataset_sample", {}).get("detail", "missing check"),
        },
    ]

    report = {
        "generated_at_utc": utc_now(),
        "scenarios": SCENARIOS,
        "results": scenario_results,
        "doctor": doctor,
        "ok": all(x["ok"] for x in scenario_results),
    }
    return report["ok"], report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run deterministic parity smoke checks for Project X")
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--out", type=str, default="results/parity/projectx_parity_latest.json")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    ok, report = build_report(root)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[parity] ok={ok}")
    for item in report["results"]:
        state = "OK" if item["ok"] else "FAIL"
        print(f"- {state} {item['name']}: {item['detail']}")
    print(f"[parity] report: {out}")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
