# Stratégie de tests

La suite lancée en intégration continue est décrite dans [le guide de développement](development.md). Le texte ci-dessous explique pourquoi les tests média ne comparent pas des fichiers binaires. Le nom interne du projet y reste Project X.

# Testing strategy for Project X

This project is not a classic CRUD app. It is a multimodal pipeline with 3 fragile zones:
- analysis (`yt-dlp`, ASR, scoring, labeling)
- voice generation (Edge / Coqui / Piper / fallback)
- video generation (Wav2Lip / ffmpeg fallback)

Because of that, the right approach is **not** “test everything end-to-end all the time”. The right approach is a layered strategy aligned with the test pyramid and media/ML constraints.

## External best practices applied here

Based on current public guidance and common industry practice:
- `pytest` recommends a dedicated `tests/` layout, strict configuration, and predictable discovery.
- Martin Fowler's practical test pyramid recommends many fast low-level tests, fewer integration tests, and very few end-to-end tests.
- PyTorch reproducibility guidance recommends explicit seeding, pinned environments, and accepting that some model paths remain only partially deterministic.
- For media/ML systems, the common pattern is to validate **contracts and metrics**, not exact binary equality of audio/video files.

## Core rule for this repo

For generated audio/video, do **not** assert exact bytes or exact pixels.
Instead, assert:
- file exists
- duration is in an expected range
- codec/container is valid
- pipeline selected the expected engine/fallback
- quality metrics stay above threshold
- regression metrics improve or stay within tolerance

## Test pyramid adapted to Project X

### 1. Unit tests — majority of tests
These must run in seconds and use no network, no GPU, and no real model inference.

Recommended targets:
- score normalization helpers
- engine normalization helpers
- path resolution helpers
- text preparation for TTS
- chunk splitting for neural TTS
- fallback ordering logic
- metadata ranking logic (prefer sample with real coach media)
- lipsync command selection logic

Good examples in this repo:
- dashboard engine normalization and sample ranking
- `_render_coach_video()` attempt ordering
- TTS preprocessing and chunk policy

### 2. Integration tests — local and narrow
These test one boundary at a time, using local files and subprocesses.

Recommended targets:
- dashboard API with local `.sample.json` fixtures
- ffmpeg crop/mux operations on tiny fixture media
- TTS engine wrapper contract: output file is created and has sane duration
- Wav2Lip wrapper contract: command builds, output path is produced, fallback works
- SyncNet evaluation parser contract

Rules:
- keep clips short (3s to 12s)
- use local fixture files only
- avoid YouTube/network in regular CI
- prefer CPU-friendly smoke paths by default

### 3. Quality regression tests — metric-based
This is the most important layer for multimodal output.

#### Analysis quality gates
Track and threshold:
- transcript word count
- speech ratio
- average logprob / no-speech probability
- section coverage
- readiness gate status

Recommended assertions:
- `speech_ratio >= floor`
- `words >= floor`
- no missing transcript artifacts
- output JSON contains required keys

#### Voice quality gates
Track and threshold:
- generated file exists
- WAV duration roughly matches text length expectation
- WPM estimate is within acceptable band
- audio peak / RMS not obviously broken
- no silent file / near-empty file

Recommended assertions:
- size > minimum
- duration in tolerance band
- estimated WPM within target band
- engine metadata recorded

#### Video quality gates
Track and threshold:
- generated file exists
- expected engine used (`wav2lip` / fallback)
- ffmpeg/decoder can read file
- lip-sync quality via SyncNet metrics

Recommended assertions:
- `confidence >= threshold`
- `abs(offset) <= threshold`
- `min_dist <= threshold`

Important: thresholds should be tuned per fixture family, not globally guessed once.

## Concrete test matrix for this project

### Analysis
**Fast/unit**
- scoring helpers
- dashboard health math
- sample selection/ranking

**Integration**
- one small local transcript fixture -> full parsing/summary contract
- one local sample JSON -> dashboard `/api/samples`, `/api/stats`, `/api/health`

**Nightly/heavy**
- one end-to-end URL per vertical
- compare output schema + key quality metrics against previous baseline

### Voice
**Fast/unit**
- `_prepare_tts_text()`
- chunk splitting
- voice selection policy
- profile adaptation math

**Integration**
- synthesize 1–2 short sentences per engine
- assert file existence, duration band, non-silence

**Nightly/heavy**
- one paragraph per supported engine/locale
- compare WPM, RMS, clipping, and subjective spot-check sample

### Video
**Fast/unit**
- Wav2Lip attempt order
- project coach video detection
- fallback selection logic

**Integration**
- 6s local clip with Wav2Lip
- 6s local clip with ffmpeg fallback
- SyncNet evaluation parser and report generation

**Nightly/heavy**
- 2 or 3 real coach audios
- generate candidate variants
- score with SyncNet
- persist JSON trend reports

## Best practices for generated media testing

### 1. Use tiny golden fixtures
Keep a few short stable fixtures in the repo:
- 1 short WAV (3s–6s)
- 1 short coach video clip
- 1 or 2 `.sample.json` fixtures

### 2. Separate smoke vs quality tests
- smoke tests: prove pipeline works
- quality tests: prove outputs are still acceptable

Do not mix them.

### 3. Make heavy tests opt-in
Use markers such as:
- `unit`
- `integration`
- `slow`
- `gpu`

Typical workflow:
- PR: `unit + integration`
- nightly/manual: `slow + gpu`

### 4. Prefer thresholds over exact equality
For media and ML, exact output matching is brittle.
Use tolerances and ranges.

### 5. Persist evaluation artifacts
Each heavy run should write:
- input IDs
- engine used
- generated output paths
- SyncNet metrics
- TTS metrics
- timestamps

That turns testing into trend analysis, not just pass/fail.

### 6. Control randomness where possible
For ML-related code:
- set Python / NumPy / Torch seeds when relevant
- pin model/runtime versions for CI
- document which tests are non-deterministic
- keep tolerances realistic

### 7. Avoid network in standard automated tests
Regular automated tests should not depend on:
- YouTube availability
- external TTS services unless explicitly marked
- remote model downloads

Use local fixtures and pre-downloaded weights.

## Suggested CI stages

### Stage 1 — fast feedback
Run on every change:
- import smoke
- dashboard API tests
- ranking/normalization tests
- command-selection tests

Target time: under 1–2 minutes.

### Stage 2 — local integration
Run on main branch / larger PRs:
- ffmpeg smoke
- local TTS smoke
- local Wav2Lip contract smoke
- sample JSON contract tests

Target time: a few minutes.

### Stage 3 — nightly quality regression
Run daily or manually:
- full end-to-end sample generation
- SyncNet scoring
- compare to previous JSON baselines
- flag regressions in confidence / offset / min distance

## What should be added next in this repo

Priority order:
1. stable `tests/` suite for dashboard + video strategy helpers
2. tiny fixture set under `tests/fixtures/`
3. smoke test for TTS contract
4. smoke test for SyncNet report generation
5. nightly script that compares latest quality JSON against previous baseline

## Initial thresholds to start with

These are starting points, not absolutes:
- analysis: transcript words > 50, speech ratio > 0.25
- voice: output size > 4 KB, non-silent, WPM in expected band
- video: SyncNet confidence should not regress against current project baseline on chosen fixture

For this project, baselines should be stored in `results/*.json` and updated only after deliberate review.
