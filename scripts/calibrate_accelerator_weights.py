from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

try:
    from sklearn.linear_model import LogisticRegression
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"scikit-learn is required: {exc}")


ROOT = Path(__file__).resolve().parents[1]
DIMS = [
    "problem",
    "solution",
    "market",
    "traction",
    "business_model",
    "team",
    "ask",
    "unique_insight",
]


def _label_from_sample(sample: dict[str, Any]) -> int | None:
    auto = sample.get("auto_labeling") or {}
    outcome = auto.get("outcome_label")
    if isinstance(outcome, str):
        val = outcome.strip().lower()
        if val in {"accepted", "pass", "funded", "deal", "yes"}:
            return 1
        if val in {"rejected", "fail", "no", "no_deal"}:
            return 0

    training = str(sample.get("training_label") or "").lower()
    if any(k in training for k in ["accepted", "funded", "deal", "winner"]):
        return 1
    if any(k in training for k in ["rejected", "no_deal", "declined"]):
        return 0
    return None


def _extract_features(sample: dict[str, Any]) -> list[float] | None:
    content = (sample.get("content_analysis") or {}).get("dimensions") or {}
    if not isinstance(content, dict):
        return None
    feats = []
    for d in DIMS:
        v = content.get(d)
        if v is None:
            return None
        feats.append(float(v))
    return feats


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate YC weights with logistic regression")
    parser.add_argument("--raw-root", default="data/raw_training_10000_20260411")
    parser.add_argument("--out", default="data/assets/calibrated_accelerator_weights.json")
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    if not raw_root.is_absolute():
        raw_root = ROOT / raw_root

    X = []
    y = []
    for sample_file in raw_root.rglob("*.sample.json"):
        try:
            sample = json.loads(sample_file.read_text(encoding="utf-8"))
        except Exception:
            continue

        label = _label_from_sample(sample)
        feats = _extract_features(sample)
        if label is None or feats is None:
            continue
        X.append(feats)
        y.append(label)

    if len(X) < 40:
        raise SystemExit(f"Not enough labeled samples for calibration: {len(X)}")

    Xn = np.asarray(X, dtype=np.float32)
    yn = np.asarray(y, dtype=np.int32)

    unique_classes = np.unique(yn)
    if unique_classes.size < 2:
        # Degenerate label distribution: use feature variance as a proxy until
        # both classes are represented in the dataset.
        variances = np.var(Xn, axis=0)
        variances = np.maximum(variances, 1e-6)
        weights = variances / float(np.sum(variances))
        payload = {
            "sample_count": int(len(X)),
            "positive_count": int(int(yn.sum())),
            "negative_count": int(int((1 - yn).sum())),
            "weights": {d: round(float(w), 6) for d, w in zip(DIMS, weights)},
            "intercept": 0.0,
            "calibration_mode": "variance_fallback_single_class",
        }
    else:
        model = LogisticRegression(max_iter=2000, class_weight="balanced")
        model.fit(Xn, yn)

        coefs = np.maximum(model.coef_[0], 0.0)
        if float(coefs.sum()) <= 0.0:
            coefs = np.abs(model.coef_[0])
        weights = coefs / max(float(coefs.sum()), 1e-9)

        payload = {
            "sample_count": int(len(X)),
            "positive_count": int(int(yn.sum())),
            "negative_count": int(int((1 - yn).sum())),
            "weights": {d: round(float(w), 6) for d, w in zip(DIMS, weights)},
            "intercept": float(model.intercept_[0]),
            "calibration_mode": "logistic_regression",
        }

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[calibrate] wrote {out}")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
