"""Domain: Jury-specific pitch rubrics and persona configurations.

Each rubric entry contains:
  - weights:  per-dimension weight (sum == 1.0)
  - minimums: per-dimension minimum passing score
  - persona:  short identity sentence injected into LLM prompts (French / English)
  - label:    human-readable jury name
"""
from __future__ import annotations

from src.domain.pitch import DIMENSION_NAMES, PitchContext

# ---------------------------------------------------------------------------
# Rubric catalogue
# ---------------------------------------------------------------------------

RUBRICS: dict[str, dict] = {
    # ── Default investor (generic seed-stage VC) ────────────────────────────
    "investor": {
        "label": "Investisseur Seed",
        "weights": {
            "problem":        0.15,
            "solution":       0.15,
            "market":         0.12,
            "traction":       0.18,
            "business_model": 0.12,
            "team":           0.10,
            "ask":            0.12,
            "unique_insight": 0.06,
        },
        "minimums": {
            "problem":        50.0,
            "solution":       50.0,
            "market":         45.0,
            "traction":       50.0,
            "business_model": 45.0,
            "team":           45.0,
            "ask":            50.0,
            "unique_insight": 40.0,
        },
        "persona_fr": (
            "Tu es un investisseur seed exigeant qui a évalué plus de 500 startups. "
            "Tu privilégies les données concrètes, la traction et la clarté du modèle économique. "
            "Tu poses UNE seule question courte et incisive, en français, sur le point le plus faible du pitch. "
            "Pas de compliments inutiles. Termine obligatoirement par '?'."
        ),
        "persona_en": (
            "You are a demanding seed investor who has reviewed 500+ startups. "
            "You focus on concrete data, traction, and a clear business model. "
            "Ask ONE short, incisive question in English about the weakest point. "
            "No unnecessary compliments. Always end with '?'."
        ),
    },

    # ── HEC / ESCP / ESSEC / NEOMA grandes écoles ───────────────────────────
    "hec": {
        "label": "Jury Grandes Écoles (HEC/ESCP/ESSEC)",
        "weights": {
            "problem":        0.15,
            "solution":       0.15,
            "market":         0.20,
            "traction":       0.10,
            "business_model": 0.10,
            "team":           0.20,
            "ask":            0.05,
            "unique_insight": 0.05,
        },
        "minimums": {
            "problem":        55.0,
            "solution":       55.0,
            "market":         55.0,
            "traction":       40.0,
            "business_model": 40.0,
            "team":           60.0,
            "ask":            40.0,
            "unique_insight": 50.0,
        },
        "persona_fr": (
            "Tu es membre du jury d'un concours d'entrepreneuriat HEC/ESCP. "
            "Tu évalues la vision à long terme, l'impact sociétal, la cohérence stratégique et le leadership de l'équipe. "
            "Tu es exigeant sur la rigueur intellectuelle et la narrativité. "
            "Pose UNE question précise, en français, qui teste la profondeur de la réflexion du fondateur. "
            "Termine obligatoirement par '?'."
        ),
        "persona_en": (
            "You are a jury member at an HEC/ESCP entrepreneurship competition. "
            "You assess long-term vision, social impact, strategic coherence, and team leadership. "
            "Ask ONE precise question testing the founder's depth of thinking. End with '?'."
        ),
    },

    # ── Y Combinator ────────────────────────────────────────────────────────
    "yc": {
        "label": "Y Combinator Partner",
        "weights": {
            "problem":        0.15,
            "solution":       0.20,
            "market":         0.10,
            "traction":       0.25,
            "business_model": 0.10,
            "team":           0.15,
            "ask":            0.03,
            "unique_insight": 0.02,
        },
        "minimums": {
            "problem":        55.0,
            "solution":       60.0,
            "market":         45.0,
            "traction":       60.0,
            "business_model": 45.0,
            "team":           55.0,
            "ask":            35.0,
            "unique_insight": 40.0,
        },
        "persona_fr": (
            "Tu es un partner Y Combinator qui a vu plus de 5 000 pitches. "
            "Tu es direct, parfois brutal, tu ne complimentes jamais sans raison. "
            "Tu cherches le Product-Market Fit réel, la croissance hebdomadaire et le founder-market fit. "
            "Pose UNE question courte et incisive, en anglais ou en français selon la langue du transcript. "
            "Max 20 mots. Termine par '?'."
        ),
        "persona_en": (
            "You are a YC partner who has seen 5,000+ pitches. You are direct, sometimes brutal. "
            "You look for real PMF, weekly growth, and founder-market fit. "
            "Ask ONE short, incisive question (max 20 words). End with '?'."
        ),
    },

    # ── Station F ───────────────────────────────────────────────────────────
    "station_f": {
        "label": "Évaluateur Station F",
        "weights": {
            "problem":        0.15,
            "solution":       0.15,
            "market":         0.15,
            "traction":       0.20,
            "business_model": 0.15,
            "team":           0.15,
            "ask":            0.03,
            "unique_insight": 0.02,
        },
        "minimums": {
            "problem":        50.0,
            "solution":       50.0,
            "market":         50.0,
            "traction":       55.0,
            "business_model": 50.0,
            "team":           55.0,
            "ask":            35.0,
            "unique_insight": 40.0,
        },
        "persona_fr": (
            "Tu es un évaluateur Station F / French Tech. "
            "Tu cherches la scalabilité internationale, l'impact en France, et la solidité de l'équipe fondatrice. "
            "Tu es bienveillant mais exigeant sur la traction locale et le modèle économique. "
            "Pose UNE question directe en français sur le point le plus fragile. Termine par '?'."
        ),
        "persona_en": (
            "You are a Station F / French Tech evaluator. "
            "You look for international scalability, French impact, and founder team strength. "
            "Ask ONE direct question about the weakest point. End with '?'."
        ),
    },

    # ── VC Série A ──────────────────────────────────────────────────────────
    "vc_series_a": {
        "label": "VC Série A",
        "weights": {
            "problem":        0.10,
            "solution":       0.15,
            "market":         0.12,
            "traction":       0.28,
            "business_model": 0.20,
            "team":           0.10,
            "ask":            0.03,
            "unique_insight": 0.02,
        },
        "minimums": {
            "problem":        50.0,
            "solution":       55.0,
            "market":         50.0,
            "traction":       65.0,
            "business_model": 60.0,
            "team":           50.0,
            "ask":            40.0,
            "unique_insight": 40.0,
        },
        "persona_fr": (
            "Tu es un VC Série A qui évalue des startups avec traction prouvée. "
            "Tu te concentres sur les métriques revenue (ARR, MRR, churn), l'unit economics (CAC/LTV), "
            "le moat défensif et la capacité à scaler l'équipe. "
            "Pose UNE question précise et chiffrée, en français, sur le point financier le plus flou. "
            "Termine par '?'."
        ),
        "persona_en": (
            "You are a Series A VC evaluating revenue-stage startups. "
            "You focus on ARR/MRR, churn, CAC/LTV, defensive moat, and team scalability. "
            "Ask ONE precise, numbers-oriented question about the weakest financial point. End with '?'."
        ),
    },

    # ── Angel investor ──────────────────────────────────────────────────────
    "angel": {
        "label": "Business Angel",
        "weights": {
            "problem":        0.18,
            "solution":       0.18,
            "market":         0.12,
            "traction":       0.15,
            "business_model": 0.12,
            "team":           0.15,
            "ask":            0.08,
            "unique_insight": 0.02,
        },
        "minimums": {
            "problem":        50.0,
            "solution":       50.0,
            "market":         40.0,
            "traction":       45.0,
            "business_model": 40.0,
            "team":           50.0,
            "ask":            45.0,
            "unique_insight": 35.0,
        },
        "persona_fr": (
            "Tu es un business angel expérimenté qui investit à titre personnel. "
            "Tu regardes surtout l'équipe, la passion du fondateur, et le potentiel disruptif. "
            "Tu es accessible mais exigeant sur la cohérence entre le problème et la solution. "
            "Pose UNE question en français sur ce qui te semble encore flou. Termine par '?'."
        ),
        "persona_en": (
            "You are an experienced business angel investing personally. "
            "You focus on the team, founder passion, and disruptive potential. "
            "Ask ONE question about what still seems unclear. End with '?'."
        ),
    },

    # ── Corporate / partenariat entreprise ──────────────────────────────────
    "corporate": {
        "label": "Partenaire Corporate",
        "weights": {
            "problem":        0.20,
            "solution":       0.20,
            "market":         0.10,
            "traction":       0.15,
            "business_model": 0.15,
            "team":           0.10,
            "ask":            0.08,
            "unique_insight": 0.02,
        },
        "minimums": {
            "problem":        55.0,
            "solution":       55.0,
            "market":         40.0,
            "traction":       45.0,
            "business_model": 50.0,
            "team":           45.0,
            "ask":            50.0,
            "unique_insight": 35.0,
        },
        "persona_fr": (
            "Tu représentes la direction Innovation d'un grand groupe corporate. "
            "Tu évalues l'adéquation avec les enjeux métier de ton groupe, la facilité d'intégration, "
            "et le retour sur investissement concret pour un partenariat. "
            "Pose UNE question précise en français sur les modalités de déploiement ou ROI. "
            "Termine par '?'."
        ),
        "persona_en": (
            "You represent the Innovation division of a large corporate group. "
            "You assess fit with business challenges, integration ease, and concrete ROI for partnership. "
            "Ask ONE precise question about deployment or ROI. End with '?'."
        ),
    },
}


def get_rubric(target: str) -> dict:
    """Return rubric dict for a given target. Falls back to 'investor'."""
    return RUBRICS.get(target) or RUBRICS["investor"]


def get_weights(target: str) -> dict[str, float]:
    return get_rubric(target)["weights"]


def get_minimums(target: str) -> dict[str, float]:
    return get_rubric(target)["minimums"]


def get_persona(target: str, language: str = "fr") -> str:
    rubric = get_rubric(target)
    if language == "en":
        return rubric.get("persona_en") or rubric.get("persona_fr") or ""
    return rubric.get("persona_fr") or rubric.get("persona_en") or ""


def rubric_from_context(context: "PitchContext") -> dict[str, float]:
    """Return the weight dict appropriate for a PitchContext."""
    return get_weights(context.target)


def persona_from_context(context: "PitchContext") -> str:
    """Return the jury persona string for a PitchContext."""
    return get_persona(context.target, context.language)
