from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "src" / "dashboard" / "app.py"
OUT = ROOT / "data" / "security" / "dashboard_contract_audit.json"


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _find_api_routes(text: str) -> list[str]:
    routes: list[str] = []
    for m in re.finditer(r"@app\.route\(\"([^\"]+)\"", text):
        route = m.group(1)
        if route.startswith("/api/"):
            routes.append(route)
    return routes


def _has_symbol(text: str, symbol: str) -> bool:
    return symbol in text


def main() -> int:
    if not APP.exists():
        print(f"[error] file not found: {APP}")
        return 2

    text = _read_text(APP)
    api_routes = _find_api_routes(text)

    checks = {
        "before_request_guard": _has_symbol(text, "@app.before_request") and _has_symbol(text, "def enforce_api_privacy_guard"),
        "after_request_headers": _has_symbol(text, "@app.after_request") and _has_symbol(text, "X-Content-Type-Options"),
        "integration_registry_route": _has_symbol(text, '@app.route("/api/integrations")'),
        "media_contract_helper": _has_symbol(text, "def _to_media_ref") and _has_symbol(text, "def _guess_media_mime"),
        "media_contract_in_samples": _has_symbol(text, '"coach_audio": _to_media_ref') and _has_symbol(text, '"coach_video": _to_media_ref'),
    }

    missing_checks = [name for name, ok in checks.items() if not ok]

    report = {
        "target": str(APP.relative_to(ROOT).as_posix()),
        "api_route_count": len(api_routes),
        "api_routes": sorted(api_routes),
        "checks": checks,
        "status": "ok" if not missing_checks else "needs_attention",
        "missing_checks": missing_checks,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[ok] audited: {APP}")
    print(f"[ok] api routes: {len(api_routes)}")
    print(f"[ok] status: {report['status']}")
    print(f"[ok] report: {OUT}")

    return 0 if not missing_checks else 1


if __name__ == "__main__":
    raise SystemExit(main())
