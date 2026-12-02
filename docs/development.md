# Development

## Environment

Python 3.11 or newer.

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
pip install -r requirements-dev.txt
copy .env.example .env
```

macOS and Linux:

```bash
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
```

`requirements-dev.txt` installs the application dependencies and pytest.

## Tests that keep the repository light

These tests download nothing and need no key:

```bash
python -m pytest tests/test_domain_layer.py tests/test_engine_contract.py tests/test_cloud_storage.py tests/test_training_config.py tests/test_manifests.py tests/test_quality_gate.py tests/test_external_code_safety_scan.py tests/test_external_knowledge_intake.py tests/test_coach_live_summary.py tests/test_evaluate_lipsync.py -q
```

This is the suite GitHub Actions runs on every push and every pull request. It covers the domain, the manifests, the training config, and file checks.

The other tests in `tests/` touch the application, video, or heavy libraries. Run them locally when you change those areas.

## Run the application

```bash
python -m src.dashboard.app
```

The dashboard listens on port 5050, or on the next free port if that one is taken. The first launch creates `data/pitch_coach.db` and prints an activation code for registration.

## What does not get committed

- `.env` and any real key
- `data/`, `models/`, `checkpoints/`, `results/`
- a virtual environment
- the `NEOMA_Venture_LAB/` folder

## Style

The domain stays free of frameworks. A new function that scores a presentation goes in `src/domain` or `src/evaluation`, not in a Flask route. Routes call the domain. They do not recompute the score.
