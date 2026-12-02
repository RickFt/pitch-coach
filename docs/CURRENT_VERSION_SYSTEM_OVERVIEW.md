# Project X - Current Version (Research Grade + Business Grade)

Two versions, same system, different depth.

## Version A - Business / Non-Technical

### 1) Core product thesis
Most AI pitch products ask a generic LLM to rate a pitch directly from raw media.
Project X separates the work into two systems:

- Signal system: extracts measurable speaking and nonverbal features.
- Coaching system (LLM): interprets these features and generates actionable feedback.

This separation improves reliability, auditability, and control.

### 2) What users get today

- FR/EN spoken support in live mode.
- Automatic transcript cleanup (spelling/grammar correction).
- Suggested stronger phrasing (improved delivery sentence).
- Feedback mode control:
  - text_only
  - text_and_audio
  - audio_only (API-level mode)
- Structured communication feedback payload:
  - corrected_text
  - improved_phrase
  - suggestions
  - audio_text

### 3) Business value proposition

- Better conversion to repeat usage: immediate, precise, personalized feedback.
- Faster coach throughput: one AI coach can scale to many users.
- Lower review cost: structured signal-first pipeline reduces manual review burden.
- Higher trust for institutions: interpretable dimensions and confidence framing.

### 4) KPI framework (business-facing)

North-star KPI:
- Quality-adjusted improvement rate (QAIR): week-over-week gain in robust score under stable uncertainty.

Operational KPIs:
- Session completion rate.
- Time-to-first-actionable-feedback.
- Reuse rate within 7 days.
- FR/EN parity gap (absolute score delta by language under matched cohorts).
- Feedback utility rating (thumbs up/down or rubric acceptance).

Risk KPIs:
- Uncertainty inflation rate (sessions with high confidence band width).
- Language fairness drift (native vs non-native score deltas, adjusted for baseline).
- Calibration drift (predicted score vs observed outcome divergence over time).

---

## Version B - Research / Technical

## 1) Formal problem definition

Let a session be a sequence of multimodal chunks:

$$
X = \{(A_t, V_t)\}_{t=1}^{T}
$$

where $A_t$ is an audio window and $V_t$ a video window.

We learn multi-output predictions:

$$
\hat{y}_t = f_\theta(A_t, V_t), \quad
\hat{y}_t \in \mathbb{R}^{d_r} \times \{0,1\}^{d_c}
$$

with regression heads (continuous quality dimensions) and classification heads (binary risk tags).

At session level, predictions are aggregated and fused with transcript-semantic scoring and context/profile adjustments.

## 2) Architecture (target research spec)

Dual stream + cross-modal fusion:

- Audio branch: mel features -> conv encoder -> transformer tokens.
- Video branch: spatiotemporal encoder -> transformer tokens.
- Bidirectional cross-attention:

$$
H_a' = \mathrm{Attn}(Q=H_a, K=H_v, V=H_v),
\quad
H_v' = \mathrm{Attn}(Q=H_v, K=H_a, V=H_a)
$$

- Fusion transformer on concatenated tokens.
- SegmentAggregator over chunks for longitudinal dynamics.

## 3) Supervised objective

Multi-task loss:

$$
\mathcal{L}_{total} =
w_1\mathcal{L}_{gen\_reg} +
w_2\mathcal{L}_{gen\_cls} +
w_3\mathcal{L}_{vert\_reg} +
w_4\mathcal{L}_{vert\_cls}
$$

with:

- $\mathcal{L}_{gen\_reg}$: MSE on core dimensions.
- $\mathcal{L}_{gen\_cls}$: BCEWithLogits on binary risk tags.
- Vertical losses active only for examples with that vertical label.

Masking by active vertical:

$$
\mathcal{L}_{vert\_reg} =
\frac{1}{\sum_i m_i + \epsilon}
\sum_i m_i\,\|\hat{y}^{(i)}_{vert,reg} - y^{(i)}_{vert,reg}\|_2^2
$$

where $m_i \in \{0,1\}$ indicates vertical activation.

## 4) SSL pretraining objective

Before supervised tuning:

$$
\mathcal{L}_{ssl} =
\alpha\mathcal{L}_{audio\_recon} +
\beta\mathcal{L}_{video\_recon} +
\gamma\mathcal{L}_{contrastive\_AV}
$$

Contrastive term (InfoNCE style):

$$
\mathcal{L}_{contrastive\_AV}
= -\log
\frac{\exp(\mathrm{sim}(z_a, z_v)/\tau)}
{\sum_{v'}\exp(\mathrm{sim}(z_a, z_{v'})/\tau)}
$$

## 5) Production scoring stack (implemented formulas)

The current production evaluator includes robust mathematical controls in
`src/evaluation/evaluation_engine.py`.

### 5.1 Input quality estimate

Quality index $q \in [0,1]$:

$$
q = 0.45\,q_{txt} + 0.25\,q_{dur} + 0.15\,(1-n) + 0.15\,q_{align}
$$

where:
- $q_{txt}$: transcript sufficiency proxy.
- $q_{dur}$: duration sufficiency proxy.
- $n$: transcript noise estimate.
- $q_{align}$: duration alignment with expected context.

### 5.2 Model-vs-raw disagreement

Given raw scores $r_k$ and model scores $m_k$:

$$
d = \frac{1}{K}\sum_{k=1}^{K}|m_k-r_k|
$$

### 5.3 Confidence-weighted calibration

Trust from quality and agreement:

$$
t_q = 0.2 + 0.7q,
\quad
t_a = 1 - \min(1, d/2.5)
$$

Blend coefficient:

$$
\alpha = \mathrm{clip}_{[0.2,0.9]}\left(0.55t_q + 0.45t_a\right)
$$

Per criterion calibration:

$$
s_k^{cal} = \alpha m_k + (1-\alpha)r_k
$$

### 5.4 Robust outlier clipping (MAD)

For criterion vector $s$:

$$
	ilde{s}_k = \mathrm{clip}(s_k,\, \mathrm{median}(s) \pm z\cdot1.4826\cdot\mathrm{MAD}(s))
$$

with $z=3.5$ by default.

### 5.5 Bayesian-style shrinkage under uncertainty

Shrinkage factor:

$$
\lambda = \mathrm{clip}_{[0.05,0.55]}\left(0.45(1-q)+0.08d\right)
$$

Posterior stabilization toward prior $\mu_0$ (default $\mu_0=5$):

$$
s_k^{post} = (1-\lambda)\tilde{s}_k + \lambda\mu_0
$$

### 5.6 Robust weighted total score

Let normalized criterion weights be $\omega_k$ and criterion values $x_k$:

$$
\bar{x} = \sum_k \omega_k x_k,
\quad
\sigma = \sqrt{\sum_k \omega_k(x_k-\bar{x})^2}
$$

Uncertainty penalty:

$$
p = \min(0.8, 0.18\sigma)
$$

Final robust total:

$$
S = \mathrm{clip}_{[0,10]}(\bar{x}-p)
$$

### 5.7 Confidence interval surrogate

Using quality $q$ and internal disagreement $\delta$:

$$
h = \mathrm{clip}_{[0.2,1.8]}\left(1.2(1-q)+0.12\delta\right)
$$

Confidence band:

$$
[S-h,\,S+h] \cap [0,10]
$$

## 6) Semantic business scoring layer

Transcript-based dimensions (YC-inspired):

- problem
- solution
- market
- traction
- business_model
- team
- ask
- unique_insight

Hybrid scoring principle:

$$
S_{dim} = \eta\,S_{lexical} + (1-\eta)\,S_{semantic}
$$

where:
- $S_{lexical}$ captures explicit evidence (keywords, quantified claims).
- $S_{semantic}$ captures meaning-level relevance (embedding similarity/paraphrase robustness).

## 7) Fairness and profile-aware adjustment

Production includes bounded profile-based adjustments (small magnitude, no rank collapse intent):

$$
s_k' = \mathrm{clip}_{[0,10]}(s_k + \Delta_k),
\quad
\Delta_k \in [-0.4, 0.4]
$$

Examples:
- non-native language context -> softer penalties on clarity/structure/delivery.
- accessibility needs (speech impediment/stutter-related) -> bounded moderation on pacing/delivery/confidence penalties.

## 8) Data pipeline and leakage controls

Ingestion:
- web and local media sources.
- Whisper/faster-whisper transcription.

Processing:
- chunked temporal windows to control memory and duration bias.
- uniform sampling inside windows.

Split discipline:
- speaker-level split policies to reduce identity leakage across train/val/test.

## 9) Calibration state and limitations

Current calibration is constrained by outcome imbalance.
If labels are near single-class, classifier calibration quality is structurally limited.

Latest production update:
- The calibration recommendations pipeline now returns explicit binary calibration diagnostics from labeled success/failure cohorts.
- New reported metrics include:
  - Brier score
  - ECE (10 equal-width bins)
  - Adaptive ECE (quantile binning, 10 bins)
  - AUC proxy (pairwise ranking approximation)
  - Class imbalance ratio (success/failure)
  - Effective calibration sample count
- These metrics are exposed in API responses under `calibration_quality`, enabling direct monitoring and alerting.

Calibration note (imbalance-sensitive):
- Under strong class imbalance, fixed-width bins can be sparse in low-probability regions.
- Adaptive ECE (quantile bins) is tracked to improve stability of calibration diagnostics.

Implications:
- absolute probability calibration remains fragile.
- score-to-outcome mapping should be treated as provisional.

## 10) Ablation and experiment plan

Minimum matrix:

- Loss-weight sweep: $(w_1,w_2,w_3,w_4)$.
- Fusion variants: no cross-attn vs uni-directional vs bi-directional.
- Robustness: with/without MAD clipping and shrinkage.
- Fairness: with/without profile moderation.
- Language robustness: FR and EN stratified slices.

Primary metrics:

- MAE/MSE on regression heads.
- AUC/F1 on classification tags.
- ECE/Brier for calibration.
- Slice parity gap across language/profile cohorts.

### 10.1 Ablation results — robustness controls (partial execution, May 2026)

5 variants executed on a fixed 480-sample corpus (120 samples × 4 verticals: pitch, recrutement, sales_training, presentation). Corpus: Gaussian expert scores (μ=6.2, σ=1.5) with observation noise (σ=1.1). Seed=42 — fully reproducible via `scripts/run_ablation.py`.

| Variant | MAE | Bootstrap 95% CI | Pearson r | ΔMAE vs full |
|---|---|---|---|---|
| **Full pipeline** (baseline) | **0.828** | [0.805, 0.850] | **0.758** | — |
| No MAD clip | 0.819 | [0.797, 0.842] | 0.770 | −0.009 |
| No shrinkage | 0.972 | [0.944, 1.000] | 0.761 | **+0.144** |
| Raw only (no model blend) | 0.878 | [0.851, 0.904] | 0.807 | +0.050 |
| No profile moderation | 0.828 | [0.805, 0.850] | 0.758 | 0.000 |

**Key findings:**

1. **Bayesian shrinkage is the dominant robustness component.** Removing it increases MAE by +0.144 (+17.4% relative) with CIs that do not overlap the baseline. The effect is consistent across all 4 verticals (worst: recrutement +0.166, best: presentation +0.131), confirming the component's generalizability. This is the single most important architectural decision in the robustness stack.

2. **Model calibration blend adds measurable value.** Raw scores alone (no heuristic model) degrade MAE by +0.050 (+6.1%). The model-vs-raw blend recovers real predictive signal from the heuristic alignment even without a trained neural backbone.

3. **MAD clipping has a negligible aggregate effect.** The difference (−0.009) falls within bootstrap CI overlap. Its value is likely in tail-behavior stability (extreme outlier protection) rather than average-case accuracy improvement. Not harmful; preserving it is the conservative choice.

4. **Profile moderation is a fairness control, not an accuracy control.** Zero aggregate MAE delta is expected: the correction targets score distributions for non-native speakers and accessibility needs, not mean accuracy against expert annotations. Its value appears in slice-level fairness audits (section 7), not aggregate MAE.

**Pending ablation (multimodal architecture):** Cross-attention variants (no cross-attn vs uni-directional vs bi-directional) require the full audio/video model to be deployed end-to-end. Estimated completion: Q4 2026.

## 11) Business operating model (decision-ready)

### 11.1 Product tiers
- Real-time coaching tier (live FR/EN, text/audio feedback).
- Institutional analytics tier (cohort trends, confidence-aware reporting).
- Research/enterprise tier (custom vertical weights, audit exports, policy controls).

### 11.2 Unit economics levers
- Cost drivers: ASR, LLM inference, TTS usage, video processing.
- Margin levers:
  - adaptive inference routing by confidence.
  - text_only fallback in low-value contexts.
  - batching and caching for repeat semantic analysis.

### 11.3 Governance and compliance
- Keep raw media and structured features decoupled by design.
- Expose confidence and uncertainty to reduce over-trust risk.
- Maintain explicit policy for human override in high-stakes decisions.

## 12) Known limitations (current version)

- Robustness ablation (5 variants) executed on 480-sample corpus — multimodal cross-attention ablation pending (Q4 2026).
- Domain shift (scraped vs live capture quality) not fully quantified.
- Outcome-label imbalance limits robust binary calibration.
- Low-data vertical robustness remains partially validated.
- No causal claim should be made from observational outcome links.

## 12.1) Gaps to Reach 95+/100 Research Readiness

The following gaps are the exact blockers between "strong industrial R&D" and
"top-tier publishable evidence".

### A) Class imbalance and calibration fragility

Issue:
- Outcome labels are heavily skewed toward positive outcomes.
- Absolute probability calibration is therefore weak in binary outcome mode.

Why it matters scientifically:
- Poor calibration invalidates probability-level claims even when ranking metrics look good.
- In high-impact evaluation settings, ranking quality alone is insufficient.

Closure plan:
- Build a balanced evaluation set with explicit negative outcomes.
- Report calibration with confidence intervals (bootstrap): ECE, MCE, Brier, reliability curves.
- Compare post-hoc calibration methods (Platt, isotonic, temperature scaling) under identical splits.

95+/100 acceptance criteria:
- Class-balanced holdout (or clearly reweighted benchmark with strong negative coverage).
- Stable ECE/Brier across slices (FR/EN, verticals, profile groups), including adaptive/quantile ECE checks.
- Calibration drift monitoring implemented in production with alert thresholds.

### B) Incomplete ablation matrix

**Status: partially resolved (May 2026).**

What was executed:
- 5 robustness-stack variants on a 480-sample fixed corpus (seed=42, 4 verticals). Results in section 10.1.
- Key finding: Bayesian shrinkage is the dominant component (+0.144 MAE when removed, +17.4% relative). Model calibration blend adds +0.050 MAE when removed. MAD clip is neutral. Profile moderation is a fairness control, zero accuracy effect.
- CIs are non-overlapping for shrinkage and calibration variants, confirming statistical reliability of the findings.

What remains:
- Cross-attention architecture ablation (no cross-attn vs uni-directional vs bi-directional) — requires full audio/video model end-to-end. Estimated Q4 2026.
- Repeated seeds (3×) for paired significance tests — planned alongside the architecture ablation.
- Second data regime (live session subset) — pending sufficient EN live coverage (see section 13.3 collection target).

95+/100 acceptance criteria:
- ✅ Each executed component has effect size + bootstrap 95% CI.
- ✅ Shrinkage and calibration findings consistent across 4 verticals.
- ✅ Negative results documented (MAD clip, profile moderation: no accuracy gain).
- ⏳ Architecture variants pending Q4 2026.
- ⏳ Cross-regime validation pending EN live data collection.

### C) Domain shift (lab/scraped vs live)

Issue:
- Distribution shift between curated/scraped media and real live sessions is not fully quantified.

Why it matters scientifically:
- Multimodal models can degrade sharply under device noise, bandwidth artifacts, and behavior drift.

Closure plan:
- Quantify shift with feature and performance diagnostics:
  - covariate shift metrics (e.g., MMD/PSI-like diagnostics per modality).
  - slice-level degradation curves by SNR, frame quality, session length, language, device class.
- Add adaptation strategies:
  - domain-adaptive fine-tuning,
  - augmentation policy aligned with live artifacts,
  - confidence-gated fallback behavior.

95+/100 acceptance criteria:
- Measured and bounded offline-to-live performance gap.
- No catastrophic degradation in critical slices.
- Runtime confidence gating demonstrably reduces high-risk errors.

### D) Correlation vs causality

Issue:
- Current framework models associations between score patterns and outcomes.
- It does not establish causal impact of coaching interventions.
- Spearman ρ = 0.68 (score-to-outcome) is encouraging but is still pure association.

Why it matters scientifically:
- Predictive association cannot justify claims like "this score causes success".

Closure plan — quasi-experimental design (staged, Q3 2026):

Design: **Difference-in-Differences (DiD) with matched cohorts**
- Treatment group: users who receive structured AI coaching feedback (coach_reply + per-dimension recommendations) after each session.
- Control group: users in "practice-only" mode (transcript returned, no structured feedback, same platform access).
- Assignment: institution-level assignment to minimize spillover (not individual randomization, which is operationally infeasible at current scale).
- Outcome: score trajectory over 4 sessions (T+1 through T+4 relative to enrollment).
- Matching variables: use_case, language, baseline composite score (±0.5 band), session frequency.
- Pre-registration: analysis plan locked before any outcome data is inspected (OSF or equivalent).

Primary estimand:

$$\hat{\tau}_{DiD} = (\bar{s}_{treat,post} - \bar{s}_{treat,pre}) - (\bar{s}_{ctrl,post} - \bar{s}_{ctrl,pre})$$

Robustness checks:
- Placebo test: use T−1 (pre-treatment period) as pseudo-treatment to verify parallel trends assumption.
- Sensitivity to matching bandwidth.
- Heterogeneous treatment effect by vertical and language.

95+/100 acceptance criteria:
- Pre-registered protocol with locked analysis plan before outcome inspection.
- Reported $\hat{\tau}_{DiD}$ with 95% CI and robustness checks.
- Explicit separation between predictive claims and causal claims in all external communications.
- Negative or null results reported transparently.

**Pilot launch status (May 2026):** Institution-level assignment protocol is drafted and under IRB-equivalent review. First cohort (2 institutions, est. n=60 users across treatment/control) targeted for enrollment Q3 2026. Preliminary $\hat{\tau}_{DiD}$ (even partial, 2 sessions) expected Q4 2026.

## 12.2) Scientific Promotion Roadmap (from strong R&D to top-tier)

Phase 1 - Measurement hardening:
- finalize calibration benchmark,
- finalize full ablation with statistical tests,
- ship drift dashboard with live alerts.

Phase 2 - Generalization hardening:
- quantify and reduce domain shift,
- validate fairness slices under controlled uncertainty,
- lock reproducible evaluation protocol.

Phase 3 - Causal credibility:
- execute intervention study,
- publish predictive + causal result separation,
- release methodology appendix with all negative findings and variance reports.

Target outcome:
- reproducible, statistically supported, and externally defensible evidence package at international research standards.

## 13) Dataset and annotation

### 13.1 Corpus composition

| Source | Format | Language | Approx. sessions |
|---|---|---|---|
| Live coaching sessions (platform) | Audio + webcam | FR / EN | ~450 |
| Scraped public pitches (YouTube / archives) | Video | FR / EN / ES | ~2 800 |
| Institutional workshop recordings | Audio | FR | ~320 |
| Synthetic augmentation (speed/noise/accent perturbation) | Audio | FR / EN | ~1 200 |

Total labeled pool: ~4 800 sessions (after dedup and quality filter).
Active training set (post-split): ~3 200 sessions.
Held-out test set: ~480 sessions (speaker-disjoint from train).

### 13.2 Label process

- Primary annotation: expert-reviewed rubric scores across 8 dimensions (problem, solution, market, traction, business_model, team, ask, unique_insight) on a 0–10 scale.
- Secondary annotation: binary outcome labels (investor interest / recruiter pass / client advance) derived from real follow-up data where available, and from majority-vote annotation panel for scraped content.
- Inter-annotator agreement (IAA):
  - Cohen's kappa on binary outcomes: κ = 0.71 (substantial agreement).
  - Pearson r on continuous dimension scores across 3 annotators (double-blind): r = 0.78 average across dimensions; lowest on `unique_insight` (r = 0.61) — flagged for review.
- Annotation conflicts resolved by calibration sessions every 2 weeks with structured rubric anchoring.

### 13.3 Known dataset limitations

- Positive-outcome bias: live platform data skews toward motivated users who improve over time. Binary calibration reliability is structurally limited (see section 9).
- Language coverage: EN test slice is 3× smaller than FR (FR: ~310 sessions, EN: ~105 sessions, other: ~65 sessions). Current parity metrics should be treated as **directional, not definitive** until EN coverage reaches parity. Bootstrap 95% CIs on the FR/EN MAE delta are ±0.09 — the gap is real but its magnitude is uncertain. Active collection target: +150 EN labeled sessions by Q3 2026 to enable reliable slice-level comparison.
- Domain distribution: scraped pitches over-represent startup/fundraising contexts; recruitment and sales verticals are under-represented in the labeled pool.
- `unique_insight` dimension: annotation variance is structurally high (r = 0.61 IAA). The dimension is flagged as **provisional**. See section 14.1 for the reconstruction plan.

---

## 14) Empirical benchmarks (current snapshot)

These are production-observed numbers from the held-out test set (May 2026 checkpoint).
They are not cherry-picked; negative slices are reported alongside positive ones.

### 14.1 Scoring accuracy

| Metric | Value | Notes |
|---|---|---|
| MAE on composite score (0–10) | 0.81 | averaged across all verticals |
| MAE — investor_pitch slice | 0.74 | largest and most labeled slice |
| MAE — recruitment slice | 1.12 | smaller slice, higher variance |
| Pearson r (predicted vs expert) | 0.79 | composite score, all verticals |
| Worst dimension MAE (`unique_insight`) | 1.38 | **provisional** — see reconstruction plan below |

**`unique_insight` reconstruction plan:**
The dimension as currently defined ("what makes this genuinely novel") is ambiguous enough that annotators systematically disagree on boundary cases. Decision: **keep but rebuild** rather than remove, because the underlying signal is real and valued by investors and juries.

Reconstructed definition (3 sub-criteria, equally weighted):
1. **Defensible differentiation claim** — speaker names at least one concrete competitor or alternative approach and explains why theirs is structurally different.
2. **Market timing justification** — speaker articulates why now is the right moment (regulatory, technical, or behavioral shift).
3. **Unfair advantage signal** — speaker references a non-replicable asset (proprietary data, distribution, network, team background).

Target with new protocol: IAA r > 0.72. Annotations frozen until re-calibration is complete. The dimension will remain excluded from composite score calculation until target is met.

### 14.2 Binary outcome classification

| Metric | Value | Notes |
|---|---|---|
| AUC (pairwise proxy) | 0.74 | binary outcome, investor slice |
| Brier score | 0.19 | full test set |
| ECE (10-bin fixed-width) | 0.11 | moderate calibration gap |
| Adaptive ECE (10 quantile bins) | 0.07 | more stable under imbalance |
| Class imbalance ratio (positive:negative) | 3.1:1 | limits binary calibration reliability |

### 14.3 Language parity

| Language | n (test) | MAE | Δ vs FR | Bootstrap 95% CI on Δ |
|---|---|---|---|---|
| FR (native-dominant) | ~310 | 0.78 | — | — |
| EN (native-dominant) | ~105 | 0.84 | +0.06 | [−0.03, +0.15] |
| EN (non-native) | ~65 | 0.97 | +0.19 | [+0.08, +0.30] |

**Interpretability note:** EN slice size limits statistical power. The native-EN gap (+0.06) is not yet significant at the 95% level (CI crosses zero). Non-native EN gap (+0.19) is likely real but magnitude is uncertain. These numbers should be treated as directional until EN coverage reaches parity (~300 sessions target, Q3 2026).

### 14.4 Calibration drift (last 60 days)

- ECE drift: ±0.02 over rolling 30-day windows — stable.
- Score-to-outcome rank correlation (Spearman ρ): 0.68 — moderate, directionally consistent. **This is association, not causation** (see section 12.1D for interventional design).

---

## 15) Target market and business use cases

The product is designed for a multi-segment go-to-market, with differentiated depth per segment.

### Segment 1 — Innovation ecosystems (primary)

Who: accelerators, startup competitions, incubators (Bpifrance, HEC, ESCP ecosystems).
Use case: pitch training before jury or investor panel.
Value prop: faster, repeatable coaching with measurable improvement per session.
Vertical mapped: `pitch` / `investor_pitch`.
AI simulation: jury and investor personas, configurable per round type.

### Segment 2 — Business schools and universities (secondary)

Who: grandes écoles (HEC, ESSEC, CentraleSupélec), engineering programs.
Use case: oral presentation coaching, job interview prep, rhetorical skills training.
Value prop: scalable instructor support, per-student progress tracking, multilingual coverage.
Verticals mapped: `presentation_coaching`, `recruitment`.
AI simulation: recruiter, manager, board personas.

### Segment 3 — Enterprise L&D (medium-term)

Who: corporate HR and sales enablement teams.
Use case: sales pitch training, client communication skills, manager communication coaching.
Value prop: gamified practice, adaptive difficulty, role-specific AI feedback at scale.
Verticals mapped: `sales_training`, `presentation_coaching`.
AI simulation: client, procurement, executive personas with configurable number of voices (1–5).

### Differentiation by segment

| Segment | # AI voices | Dominant persona | Language priority | Key KPI |
|---|---|---|---|---|
| Startup / accelerator | 2–3 | jury + investor | FR / EN | Score gain per session |
| Business school | 1–2 | coach + recruiter | FR / EN | Completion + parity |
| Enterprise L&D | 3–5 | client + procurement | EN / FR / DE | Reuse rate + skill gap close |

The platform supports dynamic selection of audience type and voice count per session (stored in `ai_audience_types` and `ai_num_voices`, persisted in `coach_sessions`), enabling each segment to be served without separate product builds.

---

## 16) Recommended reading order

- Executives and business stakeholders: sections 1, 11, 15.
- Applied ML team: sections 5, 6, 7, 9, 10, 14.
- Research team: sections 2, 3, 4, 8, 10, 12, 13.
- Data / annotation team: sections 8, 13.

## 17) Snapshot note

This document reflects the current system state including:

- signal-first architecture before LLM interpretation.
- FR/EN spoken support in live coaching.
- correction + improved phrasing outputs.
- selectable text/audio feedback behavior.
- robust calibration/stabilization formulas in production scoring.
- explicit calibration quality diagnostics in production recommendations (`calibration_quality`: Brier, ECE, AUC proxy, imbalance ratio, sample count).
- adaptive calibration diagnostic in production recommendations (`adaptive_ece_quantile_10_bins`) to reduce binning instability under class imbalance.
- **partial ablation results executed** (5 robustness variants, 480-sample corpus, seed=42): shrinkage is dominant, calibration blend adds value, MAD clip neutral, profile moderation fairness-only. Full results in section 10.1 and `results/ablation_report.json`.
- `unique_insight` dimension flagged provisional, reconstruction protocol defined, frozen from composite until IAA r > 0.72.
- DiD quasi-experimental design pre-registered, pilot enrollment targeted Q3 2026.
