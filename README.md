# Pitch Coach

[![Tests](https://github.com/RickFt/pitch-coach/actions/workflows/tests.yml/badge.svg)](https://github.com/RickFt/pitch-coach/actions/workflows/tests.yml)

Open-source engine that reviews a spoken presentation.

It looks at substance and delivery: problem, solution, market, ask, tone, pace, structure. The first use is the investor pitch. The code is meant to be reused in another product.

Part of the code still uses the internal name Project X.

## Run

Python 3.11 or newer.

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python -m src.dashboard.app
```

macOS and Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python -m src.dashboard.app
```

The dashboard listens on [http://127.0.0.1:5050](http://127.0.0.1:5050).

## Configuration

`.env` stays on your machine. `.env.example` contains examples only.

Starting the app creates a local SQLite database at `data/pitch_coach.db`. Accounts, sessions, and history stay in that file. The terminal prints an activation code, also saved in `data/pitch_coach.invite`. Use it to register. Nothing is hosted, and nothing has to stay online.

An OpenAI key is needed for transcription, written feedback, and voice. Without it the server still starts, and the local score still runs on pasted text.

A hosted Supabase project is optional. Set `PITCH_COACH_DB=supabase` plus `SUPABASE_URL` and `SUPABASE_KEY` to use one. The schema is [`supabase.sql`](supabase.sql).

## Reuse the engine

The `pitch_coach` package has no dependencies. Another project imports it without running the site:

```bash
pip install -e .
```

```python
from pitch_coach import PitchContext, extract_live_signals, get_weights

signals = extract_live_signals("Euh, peut-être que le marché est grand.", "standard")
weights = get_weights(PitchContext(target="investor").target)
```

Scores stay between 0 and 100. An unknown jury falls back to the investor rubric. The weights of each rubric sum to 1.

## Repository map

| Path | Role |
| --- | --- |
| [`src/domain`](src/domain) | Rubrics, score, session. Pure Python |
| [`src/evaluation`](src/evaluation) | Scoring engine per vertical |
| [`src/av_model`](src/av_model) | Audio and video model, training config |
| [`src/dashboard`](src/dashboard) | Web application and API |
| [`docs`](docs/README.md) | Architecture, development, tests |
| [`tests`](tests) | Tests |

The layout is detailed in [docs/architecture.md](docs/architecture.md).

## Tests

The public suite needs no key, no GPU, and no model:

```bash
python -m pytest tests/test_domain_layer.py tests/test_engine_contract.py tests/test_cloud_storage.py tests/test_training_config.py tests/test_manifests.py tests/test_quality_gate.py tests/test_external_code_safety_scan.py tests/test_external_knowledge_intake.py tests/test_coach_live_summary.py tests/test_evaluate_lipsync.py -q
```

GitHub Actions runs this suite on every push and every pull request. The procedure is in [CONTRIBUTING.md](CONTRIBUTING.md).

## What is not in the repository

Training data, checkpoints, and weights stay local (`data/`, `models/`, `checkpoints/`). Keys do too.

Wav2Lip and SadTalker are not included. Install them separately only if you generate the coach video.

Build journals live in [docs/notes](docs/notes/README.md). They are not the manual.

## Contributing

- [Contributing](CONTRIBUTING.md)
- [Code of conduct](CODE_OF_CONDUCT.md)
- [Report a vulnerability](SECURITY.md)
- [Changelog](CHANGELOG.md)

## License

[MIT](LICENSE).
