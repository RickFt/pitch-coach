# Architecture

Pitch Coach separates the judgment of a spoken presentation, the audio-video model, and the web application. The internal name in part of the code is still Project X.

```mermaid
flowchart LR
  subgraph app [Application]
    Dashboard[Flask dashboard]
    API[Session API]
  end
  subgraph core [Core]
    Domain[Domain]
    Scoring[Score and follow-up]
    Eval[Evaluation]
  end
  subgraph model [Model]
    AV[Audio-video model]
    Configs[Training configs]
  end
  Dashboard --> API
  API --> Domain
  API --> Scoring
  Eval --> Domain
  Configs --> AV
```

## Stable entry point

Another project imports `pitch_coach`. That package re-exports the domain and pulls in neither Flask, nor Supabase, nor a model. The site stays in `src.dashboard`.

## Domain

`src/domain` is pure Python. No Flask, no database, no model call.

A pitch session has a context: target audience, goal, stage, sector, language, duration. Substance is scored on eight dimensions:

- problem
- solution
- market
- traction
- business_model
- team
- ask
- unique_insight

Each dimension has a weight and a minimum. `src/domain/scoring.py` turns a transcript into speech signals (pace, filler words, hesitations) and into the coach follow-up: acknowledgement, next question, missing points.

The verticals planned for the data are `investor_pitch`, `job_interview`, `student_oral`, `recrutement`, `sales_training`, and `presentation`.

## Evaluation

`src/evaluation` holds a scoring engine per vertical: clarity, structure, pace, confidence, timing. It can run without the web interface. Training the audio-video model is a separate path, in `src/av_model`.

## Application

`src/dashboard` is a Flask application with Socket.IO. The paths are blueprints: coach, authentication, administration, institution, instructor.

A live session goes through:

| Method | Path | Role |
| --- | --- | --- |
| POST | `/api/coach/sessions` | Opens a session |
| POST | `/api/coach/sessions/<id>/turn` | Sends a speaking turn |
| GET | `/api/coach/sessions/<id>/summary` | Reads the summary |
| POST | `/api/coach/sessions/<id>/finalize` | Closes the session |
| GET | `/api/coach/users/<user_id>/progress` | Tracks progress |

The live path adds WebRTC signaling, frames for posture, and a jury state. Those routes live in the same blueprint.

Accounts and history are stored in a local SQLite database, `data/pitch_coach.db`, created the first time the app starts. A hosted Supabase project remains available by setting `PITCH_COACH_DB=supabase`. The schema is `supabase.sql`. Media files can stay local or go to S3.

## What stays outside

Weights, checkpoints, and corpora are not in the repository. Neither are Wav2Lip and SadTalker: they are video-generation tools, wired in only if you install them alongside.
