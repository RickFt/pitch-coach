"""Domain service: pitch turn scoring — pure Python, no framework deps."""
from __future__ import annotations

import re
import unicodedata

from src.domain.pitch import PitchAnalysis, PitchContext
from src.domain.coach import CoachRebound, CoachSession, LiveSignals

# ---------------------------------------------------------------------------
# Target-specific dimension questions
# Each question is crafted for the specific jury type and their priorities.
# ---------------------------------------------------------------------------

_DIMENSION_QUESTIONS_BY_TARGET: dict[str, dict[str, str]] = {
    # ── Generic investor (default) ──────────────────────────────────────────
    "investor": {
        "problem":           "Quel est le problème client le plus douloureux, concret et chiffré que vous résolvez ?",
        "solution":          "En quoi votre solution est-elle 10x meilleure que l'alternative actuelle ?",
        "market":            "Quel est votre TAM/SAM/SOM avec des hypothèses chiffrées simples ?",
        "traction":          "Quelles métriques de traction récentes prouvent l'adoption (croissance, retention, revenus) ?",
        "business_model":    "Qui paie, combien, et avec quelle marge brute aujourd'hui ?",
        "team":              "Pourquoi votre équipe est-elle la mieux placée pour gagner ce marché ?",
        "ask":               "Quel montant levez-vous, pour quels jalons précis sur 18 mois ?",
        "unique_insight":    "Pourquoi maintenant ? Quel insight unique avez-vous avant les autres ?",
        "storytelling":      "Votre pitch commence-t-il par une histoire ou un fait marquant qui accroche immédiatement l'attention ?",
        "conciseness":       "Pouvez-vous reformuler votre proposition de valeur principale en une seule phrase sans jargon ?",
        "competitive_edge":  "Que fait votre solution que aucun concurrent actuel ne peut reproduire à court terme ?",
        "financial_clarity": "Citez trois métriques financières clés : CAC, LTV et marge brute — avec des chiffres réels.",
    },
    # ── HEC / grandes écoles ────────────────────────────────────────────────
    "hec": {
        "problem":           "Quelle est la profondeur de votre compréhension du problème — avez-vous conduit une étude terrain avec des données primaires ?",
        "solution":          "Comment avez-vous validé que votre approche est supérieure à l'état de l'art académique ou industriel ?",
        "market":            "Quels sont vos sources pour la taille de marché, et quelle part pouvez-vous réalistement conquérir en 3 ans ?",
        "traction":          "Quels signaux d'adoption précoce (pilotes, lettres d'intention, utilisateurs actifs) prouvent l'intérêt du marché ?",
        "business_model":    "Comment votre modèle économique est-il viable à l'échelle et résiste-t-il à la pression concurrentielle ?",
        "team":              "Quelle est la complémentarité de l'équipe fondatrice et comment gérez-vous les désaccords stratégiques ?",
        "ask":               "Comment avez-vous défini ce montant, et quels jalons mesurables justifient chaque tranche ?",
        "unique_insight":    "Quel avantage cognitif ou structurel vous permet de voir ce que les autres n'ont pas encore vu ?",
        "storytelling":      "Votre présentation suit-elle un arc narratif clair (problème → tension → résolution) que le jury peut suivre sans effort ?",
        "conciseness":       "Pouvez-vous supprimer 30 % de votre pitch sans perdre d'information critique — qu'est-ce qui serait éliminé ?",
        "competitive_edge":  "Quelle barrière à l'entrée spécifique (données, réseau, brevet, marque) vous protège de la copie académique ou industrielle ?",
        "financial_clarity": "Votre modèle financier est-il auto-cohérent — les hypothèses de croissance sont-elles justifiées par les données terrain ?",
    },
    # ── Y Combinator ────────────────────────────────────────────────────────
    "yc": {
        "problem":           "Can you describe a specific user who has this problem and show us they would pay to solve it today?",
        "solution":          "What's the simplest version of your product that proves the core value, and who's using it right now?",
        "market":            "How do you know this market is actually big, not just theoretically big?",
        "traction":          "What's your week-over-week growth rate, and what changed recently to make it accelerate?",
        "business_model":    "What does a single customer unit economics look like — CAC, LTV, payback period?",
        "team":              "Why are you the right team to win this? What's your unfair advantage over anyone else trying to do this?",
        "ask":               "What exactly do you need from us beyond the check, and how does this $X get you to default alive?",
        "unique_insight":    "What do you know about this problem that nobody else in this room knows?",
        "storytelling":      "Tell me the story of how you discovered this problem — make me feel the pain, not just understand it.",
        "conciseness":       "Give me your entire pitch in exactly 60 seconds. No filler, no hedging — go.",
        "competitive_edge":  "Why can't Google, a well-funded startup, or an open-source project just do what you're doing?",
        "financial_clarity": "Walk me through your unit economics: one customer, from acquisition cost to lifetime value.",
    },
    # ── Station F ───────────────────────────────────────────────────────────
    "station_f": {
        "problem":           "Avez-vous validé ce problème avec des utilisateurs français réels, et quel est leur niveau de douleur sur une échelle de 1 à 10 ?",
        "solution":          "Comment votre solution s'adapte-t-elle aux spécificités réglementaires et culturelles du marché français ?",
        "market":            "Quelle est la taille du marché adressable en France en priorité, et quelle est votre stratégie d'expansion européenne ?",
        "traction":          "Quelles sont vos métriques d'adoption en France (DAU, MRR, NPS), et comment évoluent-elles mois par mois ?",
        "business_model":    "Comment monétisez-vous aujourd'hui, et quel est votre CAC moyen pour acquérir un client français ?",
        "team":              "Quel est le lien de chaque fondateur avec l'écosystème French Tech, et avez-vous déjà travaillé ensemble sous pression ?",
        "ask":               "Comment ce financement vous permettra-t-il de déployer votre solution dans au moins 3 nouvelles villes françaises ?",
        "unique_insight":    "Quel avantage spécifique avez-vous sur ce marché français par rapport à une solution américaine équivalente ?",
        "storytelling":      "Votre pitch s'ouvre-t-il sur une anecdote client réelle ou un chiffre choc qui ancre immédiatement l'attention du jury ?",
        "conciseness":       "Votre pitch peut-il être compris en moins de 90 secondes par quelqu'un qui ne connaît pas votre secteur ?",
        "competitive_edge":  "Quel avantage local (réseau, partenaire, data) rend votre solution plus difficile à reproduire par un acteur étranger ?",
        "financial_clarity": "Quel est votre revenu mensuel actuel et votre objectif MRR à 12 mois — avec les hypothèses qui le justifient ?",
    },
    # ── VC Série A ──────────────────────────────────────────────────────────
    "vc_series_a": {
        "problem":           "Dans quelle mesure votre positionnement sur ce problème est-il défendable face à des acteurs établis disposant de plus de capital ?",
        "solution":          "Quelle est la barrière technique ou de données qui empêche un concurrent bien financé de vous copier en 12 mois ?",
        "market":            "Votre estimation de marché intègre-t-elle la part capturable réaliste compte tenu de la dynamique concurrentielle actuelle ?",
        "traction":          "Quel est votre ARR actuel, votre taux de churn mensuel, et votre rythme de croissance MoM sur les 6 derniers mois ?",
        "business_model":    "Quel est votre ratio LTV/CAC par segment, et à quel horizon atteignez-vous le payback sur l'acquisition ?",
        "team":              "Comment avez-vous l'intention de structurer votre équipe dirigeante pour gérer une croissance de 3x en 18 mois ?",
        "ask":               "Quels sont précisément les 3 KPIs que vous allez atteindre avec cette levée pour justifier une Série B à 18 mois ?",
        "unique_insight":    "Quelle donnée propriétaire ou effet réseau vous confère un avantage compétitif croissant avec le temps ?",
        "storytelling":      "Votre narrative est-elle construite autour d'une tension irrésolue qui rend l'investissement urgence et non optionnel ?",
        "conciseness":       "Votre deck est-il réductible à 10 slides sans perdre d'argument — et si non, lesquels supprimeriez-vous en premier ?",
        "competitive_edge":  "Avez-vous un avantage de données ou d'effet réseau qui crée un fossé concurrentiel s'élargissant avec le temps ?",
        "financial_clarity": "Présentez votre modèle de croissance : chiffres d'aujourd'hui, 12 mois et 24 mois avec les drivers clés explicites.",
    },
    # ── Angel ───────────────────────────────────────────────────────────────
    "angel": {
        "problem":           "Avez-vous vous-même vécu ce problème, et si oui, comment cela a-t-il façonné votre vision de la solution ?",
        "solution":          "Qu'est-ce qui vous a surpris le plus lors de vos premières démonstrations produit à de vrais utilisateurs ?",
        "market":            "Comment avez-vous identifié votre premier segment cible, et pourquoi êtes-vous certain qu'il est prêt à payer ?",
        "traction":          "Parlez-moi de votre premier client payant — comment l'avez-vous convaincu, et combien paye-t-il ?",
        "business_model":    "Si vous deviez doubler vos revenus demain sans lever de fonds, quelle serait votre stratégie immédiate ?",
        "team":              "Comment avez-vous convaincu vos co-fondateurs de tout quitter pour cette aventure, et qu'est-ce qui vous lie au-delà du cap table ?",
        "ask":               "Pourquoi investir maintenant plutôt que dans 6 mois quand vous aurez plus de preuves ?",
        "unique_insight":    "Quel est l'insight contre-intuitif que vous avez découvert sur ce marché que même vos concurrents ignorent ?",
        "storytelling":      "Racontez-moi le moment exact où vous avez eu la conviction que ce problème méritait d'être résolu — l'anecdote précise.",
        "conciseness":       "Si vous n'aviez que 30 secondes dans un ascenseur, quelle serait votre phrase d'accroche unique pour ce projet ?",
        "competitive_edge":  "Qu'est-ce que vous faites déjà aujourd'hui que vos concurrents bien financés ne pourraient pas copier avant 18 mois ?",
        "financial_clarity": "Quel est votre besoin exact en cash, et combien de mois de runway cela vous donne-t-il avec vos hypothèses actuelles ?",
    },
    # ── Corporate ───────────────────────────────────────────────────────────
    "corporate": {
        "problem":           "Quel KPI métier précis de nos business units améliore votre solution, et de combien en pourcentage ?",
        "solution":          "Combien de temps faut-il pour intégrer votre solution dans un SI d'entreprise, et quelles sont les prérequis techniques ?",
        "market":            "Avez-vous déjà signé des POC ou contrats avec d'autres grands groupes comparables, et à quelles conditions ?",
        "traction":          "Quels sont vos résultats mesurables lors de vos pilotes en entreprise (ROI, gains de productivité, réduction de coûts) ?",
        "business_model":    "Quel est votre modèle de pricing pour un groupe de notre taille, et comment gérez-vous la négociation sur les volumes ?",
        "team":              "Avez-vous des référents métier ou des ex-décideurs corporate dans votre équipe pour faciliter l'adoption interne ?",
        "ask":               "Au-delà du financement, quel type de collaboration opérationnelle souhaitez-vous mettre en place avec nos équipes ?",
        "unique_insight":    "En quoi votre approche est-elle supérieure à ce que nos équipes internes ou un éditeur établi proposent déjà ?",
        "storytelling":      "Votre présentation commence-t-elle par un exemple concret de problème vécu par l'un de nos collaborateurs ou clients ?",
        "conciseness":       "Pouvez-vous résumer votre valeur ajoutée pour notre groupe en une phrase de moins de 20 mots ?",
        "competitive_edge":  "Pourquoi choisir votre solution plutôt qu'un développement interne ou un éditeur déjà référencé dans notre catalogue ?",
        "financial_clarity": "Quel est le ROI documenté de votre solution sur un déploiement type de 500 utilisateurs sur 12 mois ?",
    },
}

# Fallback for unknown targets
_DEFAULT_QUESTIONS = _DIMENSION_QUESTIONS_BY_TARGET["investor"]

_FILLER_TOKENS = {
    "euh", "heu", "hum", "ben", "du coup", "genre", "voila",
    "uh", "um", "like", "you know", "actually",
}
_WEAK_MARKERS = {
    "peut-etre", "je pense", "j'imagine", "kind of", "sort of", "maybe", "i guess",
}


def dimension_question(dim_name: str, context: PitchContext | None = None) -> str:
    target = (context.target if context else None) or "investor"
    questions = _DIMENSION_QUESTIONS_BY_TARGET.get(target) or _DEFAULT_QUESTIONS
    return questions.get(
        dim_name,
        "Peux-tu préciser ce point avec un exemple concret et chiffré ?",
    )


def build_rebound(
    transcript: str,
    session: CoachSession,
    analysis: PitchAnalysis,
    context: PitchContext | None = None,
) -> CoachRebound:
    """Compute the coach's structured rebound from a pitch turn analysis."""
    from src.domain.grounded_rebound import build_grounded_rebound

    ctx = context or getattr(session, "pitch_context", None)
    weak = analysis.dimensions.weak_dimensions(top_n=4)
    asked = set(session.asked_dimensions)
    dims = analysis.dimensions.as_dict() if analysis.dimensions is not None else {}

    mode = getattr(session, "pitch_mode", "standard")
    if getattr(session, "pitch_mode", None) == "pitch_only" or mode == "pitch_only":
        next_q = "L'analyse est en cours ou terminée. Clique sur « TERMINER » pour voir ton bilan complet."
        if weak:
            target_dim = weak[0][0]
            asked.add(target_dim)
            session.asked_dimensions = sorted(asked)
        return CoachRebound(
            ack=analysis.highlights[0] if analysis.highlights else "Merci, j'ai bien noté ton point.",
            next_question=next_q,
            missing_elements=[],
            critical_points=analysis.critical_points[:2],
            advice=analysis.concrete_advice[:2],
            transcript_excerpt=transcript[:280],
        )

    grounded = build_grounded_rebound(
        transcript,
        dimensions=dims,
        asked_dimensions=sorted(asked),
        language=getattr(session, "language", "fr") or "fr",
        previous_question=str(getattr(session, "next_question", "") or "") or None,
        fallback_feedback={
            "critical_points": list(analysis.critical_points or []),
            "concrete_advice": list(analysis.concrete_advice or []),
            "highlights": list(analysis.highlights or []),
        },
    )
    if grounded.target_dimension:
        asked.add(grounded.target_dimension)
        session.asked_dimensions = sorted(asked)

    missing_elements = [
        {
            "dimension": dim,
            "score":     round(float(score), 1),
            "hint":      dimension_question(dim, ctx),
        }
        for dim, score in weak
        if float(score) < 65
    ]

    return CoachRebound(
        ack=grounded.ack,
        next_question=grounded.next_question,
        missing_elements=missing_elements,
        critical_points=grounded.critical_points[:2] or analysis.critical_points[:2],
        advice=grounded.advice[:2] or analysis.concrete_advice[:2],
        transcript_excerpt=transcript[:280],
    )


def _fold(text: str) -> str:
    """Lowercase and drop accents so « peut-être » matches the marker « peut-etre »."""
    normalized = (
        str(text or "")
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("`", "'")
    )
    decomposed = unicodedata.normalize("NFKD", normalized.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _marker_hits(text: str, words: list[str], token: str) -> int:
    if any(ch in token for ch in " -'"):
        return text.count(token)
    return sum(1 for word in words if word == token)


def extract_live_signals(transcript: str, session_mode: str = "standard") -> LiveSignals:
    """Detect speech quality signals (fillers, hesitations, weak markers)."""
    text = str(transcript or "").strip()
    lower = _fold(text)
    words = re.findall(r"\b\w+\b", lower)
    total = len(words)

    filler_count = sum(_marker_hits(lower, words, token) for token in _FILLER_TOKENS)
    weak_count = sum(_marker_hits(lower, words, token) for token in _WEAK_MARKERS)

    hesitations = sum(1 for i in range(1, len(words)) if words[i] == words[i - 1])
    filler_pct  = round((filler_count / total) * 100.0, 1) if total else 0.0

    jury_interrupt = (
        session_mode == "live_training"
        and (filler_pct >= 8.0 or hesitations >= 2 or weak_count >= 2)
    )
    interrupt_reason: str | None = None
    if jury_interrupt:
        if filler_pct >= 8.0:
            interrupt_reason = "too_many_fillers"
        elif hesitations >= 2:
            interrupt_reason = "hesitation_pattern"
        else:
            interrupt_reason = "weak_conviction_markers"

    return LiveSignals(
        mode=session_mode,
        word_count=total,
        filler_count=filler_count,
        filler_ratio_pct=filler_pct,
        hesitation_repeats=hesitations,
        weak_marker_count=weak_count,
        rhetorical_question=(text.endswith("?") and total <= 20),
        likely_pause=("..." in text or total <= 6),
        jury_interrupt=jury_interrupt,
        interrupt_reason=interrupt_reason,
    )


def fallback_question(session: CoachSession) -> str:
    """Pick the most relevant follow-up question when LLM streaming is unavailable."""
    if not session.turns:
        return session.next_question or "Peux-tu préciser ton avantage principal en une phrase ?"
    latest_analysis = session.turns[-1].analysis
    if latest_analysis is None:
        return session.next_question or "Peux-tu préciser ton avantage principal en une phrase ?"
    asked = set(session.asked_dimensions)
    ranked = latest_analysis.dimensions.weak_dimensions()
    weakest: str | None = None
    for dim_name, _ in ranked:
        if dim_name not in asked:
            weakest = dim_name
            break
    if weakest is None and ranked:
        weakest = ranked[0][0]
    if weakest:
        asked.add(weakest)
        session.asked_dimensions = sorted(asked)
    return dimension_question(weakest) if weakest else "Peux-tu détailler avec un exemple ?"


def is_redundant_question(candidate: str, history: list[str]) -> bool:
    """Return True if *candidate* is too similar to a recent question."""
    def _normalize(t: str) -> str:
        return re.sub(r"\s+", " ", str(t or "").strip().lower())

    cand = _normalize(candidate)
    if not cand:
        return True
    recent = [_normalize(q) for q in history[-4:] if q]
    if cand in recent:
        return True
    cand_tokens = set(re.findall(r"\w+", cand))
    if not cand_tokens:
        return True
    for prev in recent:
        prev_tokens = set(re.findall(r"\w+", prev))
        if not prev_tokens:
            continue
        overlap = len(cand_tokens & prev_tokens) / max(1, len(cand_tokens | prev_tokens))
        if overlap >= 0.82:
            return True
    return False
