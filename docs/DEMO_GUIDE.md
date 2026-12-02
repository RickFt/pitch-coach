# Demo guide

The install guide is the [README](../README.md). This page describes how to run a quality cycle and read the dashboard. In the original text the project is still called Project X.

## Overview

Project X is a full AI video-coaching system that:

- **Analyzes** presenters (startup founders, interview candidates, student speakers)
- **Generates** personalized spoken coaching feedback and illustrative videos
- **Measures** progress with objective metrics (lipsync, audio quality, YC scores)
- **Validates** quality through automated cycles

## Quick start (5 minutes)

### Requirements

- Python 3.13+
- PowerShell (Windows) or bash (Linux/Mac)
- Port 5050 available

### Steps

#### 1. Run the full quality cycle

```bash
cd pitch-coach
.\scripts\run_quality_cycle.ps1
```

**What it does:**

- runs every unit test
- rebuilds the training manifests
- validates the data (manifest QA)
- checks lip synchronization (lipsync gate)

**Expected result:** `[gate] PASS` with confidence ≥ 0.30

#### 2. Start the dashboard

```bash
python -m src.dashboard.app
```

**Output:**

```
  Project X Dashboard -> http://127.0.0.1:5050
```

#### 3. Open it in the browser

Go to **http://127.0.0.1:5050**

## Dashboard navigation

### Tab 1: **Overview** (show this first in a demo)

This is the executive summary for stakeholders.

**Key indicators:**

- **Status** (top left): READY or CHECK
  - READY = every criterion passes (fine for a demo)
  - CHECK = at least one criterion fails (needs a look)
- **Reliability**: score 0–100 (85+ = grade A, 70–84 = B, 55–69 = C, <55 = D)
  - Based on: voice (40%) + video (25%) + pipeline stability (20%) + OK status (15%)
- **Total samples**: number of examples you can show
- **Latest YC score**: content-analysis score of the latest sample (0–100)
- **Best lipsync**: highest lip-sync confidence
  - ≥ 0.30 = acceptable quality
  - < 0.30 = needs work
- **Manifest**: train/val/test split for training

**Pass checks** (middle section):

```
✓ Spoken-voice coverage     78% / 75%  ✓ OK
✓ Coach-video coverage      92% / 75%  ✓ OK
✓ Pipeline success rate     95% / 90%  ✓ OK
✓ Sync quality              0.469 / 0.30 ✓ OK
✓ Manifest data             Train: 1 V:0 T:0
```

Every check should be green before you say it is ready.

**Quality reports** (table at the bottom):

Shows the best SyncNet results (lipsync evaluation) across runs.

- **Confidence**: closer to 1.0 is better
- **Offset**: shift in frames (0 is perfect)
- **Min dist**: minimum distance (lower is better)

### Tab 2: **Samples**

Detailed view of every processed example.

**First controls:**

- **Search bar**: search by title, ID, vertical, run
- **Filters**: run, TTS engine, video engine, status, gate (GO/NO-GO)
- **Sort**: date, YC score, substance, delivery

**Each card shows:**

- main YC score (left bubble, 0–100)
- delivery score (pill: clarity, rhythm, energy, structure)
- YC substance score (problem, solution, market, traction, team, ask, insight)
- visual timeline of sections (intro, pitch, team, close, and so on)
- badges: status, engines, run
- a preview of the coach feedback (critical points)
- audio playback: a button to hear the spoken coaching

**Click a card** to open the detail modal, with 6 tabs:

1. **YC Scorecard**: point-by-point analysis (8 criteria)
2. **Scores and delivery**: radar charts, audio/video/text congruence
3. **Coach feedback**: strengths, critical points, concrete advice
4. **Media**: video and audio (original + coach reply)
5. **Transcript**: full text of the speech
6. **Raw JSON**: complete export

### Tab 3: **Logs**

Pipeline run history.

**Columns:**

- **Status**: ok (green), error (red), skipped (yellow)
- **Sample ID**: unique example id
- **URL**: source YouTube link
- **Log file**: which run wrote the log
- **Date**: run timestamp

Click a row to open the matching sample in the modal.

### Tab 4: **Stats**

Aggregated statistics.

**KPIs:**

- total samples
- mean YC score
- best score
- mean delivery
- mean YC substance
- active runs

**Charts:**

- samples per run (bar chart)
- TTS engine distribution (pie chart)
- video engine distribution (pie chart)
- mean scores per YC dimension (bar chart)

## Presentation scenarios

### Scenario A: short demo (10 min)

1. **Show the status**: everything is READY
2. **Click a strong card**:
   - show the YC score (for example 74/100)
   - play the coach audio (15 sec)
3. **Open the YC Scorecard modal**:
   - the 8 criteria analyzed automatically
   - show one strong score and one weak score
4. **Go to Coach feedback**:
   - the key points identified for this presentation
5. **Quote the stats**: 87 samples analyzed, reliability 76% (B), 95% success rate

### Scenario B: technical deep dive (30 min)

1. **Overview tab**: explain every KPI
2. **Manifest**: show the train/val/test split
3. **Samples tab**: filter by run, show the progression
4. **3–4 detail modals**: YC detail, timeline, congruence
5. **Logs tab**: show stability (95% success rate)
6. **Stats tab**: trends by run and by YC dimension

### Scenario C: live Q&A with real samples

**Before the demo:**

```
Run_ID="raw_new_pitch_test4"
Vertical="investor_pitch"
```

1. Filter by run: `raw_new_pitch_test4`
2. Click a test sample
3. Play the coach audio live
4. Show the structured feedback (strengths, blocks, advice, next steps)
5. Answer questions on scoring, criteria, and reliability

## Pre-presentation checklist

- [ ] Run `.\scripts\run_quality_cycle.ps1` and wait for `[gate] PASS`
- [ ] Run `python -m src.dashboard.app`
- [ ] Open http://127.0.0.1:5050
- [ ] The **Overview** tab shows READY (green)
- [ ] At least 3 samples are visible under **Samples**
- [ ] Play a card’s audio clip (sound should play)
- [ ] Open a modal and try 2 tabs (scorecard, feedback)
- [ ] Internet works (to load YouTube links if you show them)

## Reading the scores

### Overall YC score (0–100)

- **75+**: strong pitch, ready to pitch with confidence
- **50–74**: good pitch, needs a finish
- **25–49**: weak pitch, structural feedback required
- **<25**: very weak pitch, a rewrite is recommended

### Delivery (0–100)

- **Clarity**: audibility, diction
- **Rhythm**: steady pace, useful pauses
- **Energy**: enthusiasm, conviction
- **Structure**: logic, smooth transitions

A mean of 70 or more is a solid performance.

### YC substance (0–100)

Mean of 8 criteria:

1. **Problem**: target, urgency, size
2. **Solution**: differentiation, IP, approach
3. **Market**: TAM, SAM, SOM, growth
4. **Traction**: users, MoM, revenue when it applies
5. **Business model**: revenue, unit economics
6. **Team**: key experience, why them
7. **Ask**: clear budget, use of funds
8. **Insight**: why now, proprietary view

A mean of 60 or more is fundable territory.

## Troubleshooting

### The dashboard does not start

```
python -m src.dashboard.app
# TypeError: app object is not callable?
```

Check `PYTHONPATH`:

```
$env:PYTHONPATH="."
python -m src.dashboard.app
```

### The Overview tab shows CHECK

Run the quality cycle:

```
.\scripts\run_quality_cycle.ps1
```

### No audio on playback

Check the sample’s TTS engine. A badge of `none` means no generated audio.

### Lipsync quality fails

```
[gate] FAIL: confidence 0.15 < 0.30
```

The sync model needs more training. That is acceptable for a demo. Show the raw SyncNet report (`eval_*.json`).

## Further reading

- **Architecture**: [`docs/notes/AI_LAB_MASTERPLAN.md`](notes/AI_LAB_MASTERPLAN.md)
- **Test strategy**: [`docs/TESTING_STRATEGY.md`](TESTING_STRATEGY.md)
- **Roadmap**: [`docs/notes/ROADMAP_6_MOIS.md`](notes/ROADMAP_6_MOIS.md)

## Closing notes

Strengths worth stating:

- automatic, repeatable analysis
- 8 structured YC criteria
- personalized spoken coaching
- objective metrics
- a stable pipeline (95%+ success)

Known limits, if someone asks:

- a small manifest (1–5 samples) means limited representativeness
- lipsync is still being tuned
- scoring models are still learning

Questions: see `README.md` or this document.
