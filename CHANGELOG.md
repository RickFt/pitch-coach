# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The project is `0.x`: the API can still move.

## [0.1.1] - 2026-12-02

- The engine imports through `pitch_coach`, without Flask or a database.
- Scores stay clamped between 0 and 100.
- Accented French markers (`peut-être`, `voilà`) are recognized.
- Continuous integration runs on Python 3.11 and 3.12, with Ruff on the domain.

## [0.1.0] - 2026-12-02

First public release.

- Scoring engine for a spoken presentation, on eight substance dimensions, plus delivery signals.
- Coaching session: opening, turns, summary, progress.
- Flask dashboard and Supabase schema.
- Light test suite, run in continuous integration.
- Training data, weights, and keys stay out of the repository.
