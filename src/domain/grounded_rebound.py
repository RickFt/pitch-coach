"""Evidence-grounded coach rebound — works without an LLM.

Turns a raw answer into:
  - a specific acknowledgement (quotes a real claim/metric),
  - a sharp critique of what is still missing/vague,
  - one follow-up that drills into that gap (not a random dimension template).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field


_NUM_RE = re.compile(
    r"(?i)(?<![A-Za-z])("
    r"\d+(?:[.,]\d+)?\s*%|"
    r"\d+(?:[.,]\d+)?\s*(?:k|m|md|bn|b|mio|millions?|milliards?)|"
    r"(?:€|\$|£)\s*\d+(?:[.,]\d+)?(?:\s*(?:k|m|md|bn|b))?"
    r"|"
    r"\d+(?:[.,]\d+)?\s*(?:€|\$|£)|"
    r"\d+(?:[.,]\d+)?(?:\s*(?:users?|clients?|pilotes?|pilots?|arr|mrr|nps|cac|ltv))?"
    r")(?![A-Za-z])"
)

_FILLERS = {
    "euh", "heu", "hum", "ben", "genre", "voila", "voilà", "du coup",
    "uh", "um", "like", "you know",
}
_HEDGE = {
    "peut-etre", "peutetre", "je pense", "jimagine", "on verra", "kind of",
    "sort of", "maybe", "i guess", "probably", "environ", "a peu pres",
}
_WEAK_ABS = {
    "beaucoup", "plein", "plusieurs", "des gens", "les gens", "rapidement",
    "bientot", "soon", "a lot", "many people", "huge", "énorme", "enorme",
}

_DIM_SLOTS: dict[str, dict] = {
    "problem": {
        "fr": {
            "need": "un persona précis + une douleur chiffrée (fréquence / coût / temps perdu)",
            "q": "Qui souffre exactement de ce problème, et quel chiffre mesure la douleur aujourd'hui ?",
            "probe_metric": "Ce chiffre décrit-il la douleur client (coût, temps, échec) ou seulement la taille d'un marché ?",
        },
        "en": {
            "need": "a concrete persona + quantified pain (frequency / cost / time lost)",
            "q": "Who exactly feels this pain, and what number measures it today?",
            "probe_metric": "Does that number measure customer pain, or just market size?",
        },
    },
    "solution": {
        "fr": {
            "need": "le mécanisme (comment ça marche) + un benchmark vs alternative",
            "q": "En une phrase : quel mécanisme produit le gain, et vs quelle alternative concrète ?",
            "probe_metric": "Ce chiffre est-il un résultat produit par votre solution, ou une ambition ?",
        },
        "en": {
            "need": "the mechanism (how it works) + a benchmark vs the alternative",
            "q": "In one sentence: what mechanism creates the gain, versus which concrete alternative?",
            "probe_metric": "Is that number a measured product outcome, or a target?",
        },
    },
    "market": {
        "fr": {
            "need": "une approche bottom-up (prix × clients) plutôt qu'un TAM décoratif",
            "q": "Donne ton SAM bottom-up : prix × nombre de clients adressables, avec l'hypothèse clé.",
            "probe_metric": "Ce marché est-il adressable par vous en 24 mois, ou un TAM théorique ?",
        },
        "en": {
            "need": "a bottom-up market (price × customers), not a decorative TAM",
            "q": "Give your bottom-up SAM: price × addressable customers, with the key assumption.",
            "probe_metric": "Is that market reachable by you in 24 months, or a theoretical TAM?",
        },
    },
    "traction": {
        "fr": {
            "need": "une métrique + période + cohort (signé / actif / payant)",
            "q": "Sur les {metric} évoqués : combien sont actifs chaque semaine, et quel % convertit en payant ?",
            "probe_metric": "Parmi {metric}, quelle part est réellement active et payante sur les 30 derniers jours ?",
        },
        "en": {
            "need": "a metric + timeframe + cohort (signed / active / paying)",
            "q": "Of the {metric} you mentioned: how many are weekly active, and what % convert to paid?",
            "probe_metric": "Of {metric}, what share is truly active and paying in the last 30 days?",
        },
    },
    "business_model": {
        "fr": {
            "need": "qui paie, le prix, et une unité économique (CAC / marge / payback)",
            "q": "Qui paie aujourd'hui, combien, et quel est ton payback d'acquisition ?",
            "probe_metric": "Ce chiffre est-il un prix facturé, un ARR, ou une projection ?",
        },
        "en": {
            "need": "who pays, the price, and one unit-econ metric (CAC / margin / payback)",
            "q": "Who pays today, how much, and what is your acquisition payback?",
            "probe_metric": "Is that number a billed price, ARR, or a projection?",
        },
    },
    "team": {
        "fr": {
            "need": "un unfair advantage lié au problème (domaine, data, distribution)",
            "q": "Quel avantage injuste de l'équipe est difficile à copier en 12 mois sur ce problème précis ?",
            "probe_metric": "Quel fait d'équipe prouve que vous gagnez ce marché mieux qu'un concurrent financé ?",
        },
        "en": {
            "need": "an unfair advantage tied to the problem (domain, data, distribution)",
            "q": "What team unfair advantage is hard to copy in 12 months on this exact problem?",
            "probe_metric": "What team fact proves you win this market better than a funded competitor?",
        },
    },
    "ask": {
        "fr": {
            "need": "montant + 2–3 jalons mesurables + runway",
            "q": "Quel montant exact, pour quels 2 jalons mesurables sur 18 mois, et combien de mois de runway ?",
            "probe_metric": "Comment {metric} se décompose-t-il en jalons (produit, revenus, équipe) ?",
        },
        "en": {
            "need": "amount + 2–3 measurable milestones + runway",
            "q": "Exact amount, which 2 measurable 18-month milestones, and how many months of runway?",
            "probe_metric": "How does {metric} break down across product, revenue, and hiring milestones?",
        },
    },
    "unique_insight": {
        "fr": {
            "need": "un insight non évident, testable, que les concurrents n'ont pas encore",
            "q": "Quel insight contre-intuitif avez-vous validé, et quelle preuve le rend défendable ?",
            "probe_metric": "Quelle observation terrain justifie que {metric} change la donne maintenant ?",
        },
        "en": {
            "need": "a non-obvious, testable insight competitors don't have yet",
            "q": "What counter-intuitive insight have you validated, and what proof makes it defensible?",
            "probe_metric": "What field observation makes {metric} a timing advantage now?",
        },
    },
}


def _fold(text: str) -> str:
    normalized = str(text or "").replace("\u2019", "'").replace("\u2018", "'")
    decomposed = unicodedata.normalize("NFKD", normalized.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _lang(language: str | None) -> str:
    return "fr" if str(language or "fr").lower().startswith("fr") else "en"


def extract_metrics(text: str) -> list[str]:
    found: list[str] = []
    for match in _NUM_RE.finditer(str(text or "")):
        token = re.sub(r"\s+", " ", match.group(1)).strip()
        if token and token not in found:
            found.append(token)
    return found[:6]


def extract_claim_snippets(text: str, *, max_snippets: int = 2) -> list[str]:
    raw = re.sub(r"\s+", " ", str(text or "")).strip()
    if not raw:
        return []
    parts = re.split(r"(?<=[.!?])\s+|\n+", raw)
    snippets: list[str] = []
    for part in parts:
        clean = part.strip(" -•\t")
        if len(clean) < 24:
            continue
        words = re.findall(r"\b\w+\b", clean)
        if len(words) < 5:
            continue
        if len(clean) > 140:
            clean = clean[:137].rstrip() + "…"
        snippets.append(clean)
        if len(snippets) >= max_snippets:
            break
    if not snippets and raw:
        snippets.append(raw[:140] + ("…" if len(raw) > 140 else ""))
    return snippets


def detect_answer_quality(text: str) -> dict:
    folded = _fold(text)
    words = re.findall(r"\b\w+\b", folded)
    total = max(1, len(words))
    filler = sum(1 for w in words if w in _FILLERS)
    hedge = sum(1 for token in _HEDGE if token in folded)
    vague = sum(1 for token in _WEAK_ABS if token in folded)
    metrics = extract_metrics(text)
    return {
        "word_count": len(words),
        "filler_ratio": round(filler / total, 3),
        "hedge_hits": hedge,
        "vague_hits": vague,
        "metrics": metrics,
        "has_metric": bool(metrics),
        "too_short": len(words) < 16,
        "evasive": len(words) < 24 and not metrics and vague >= 1,
    }


def infer_covered_dimensions(text: str) -> set[str]:
    folded = _fold(text)
    mapping = {
        "problem": ["probleme", "problem", "douleur", "pain", "frustration", "perte de temps", "cout"],
        "solution": ["solution", "produit", "platforme", "plateforme", "algorithme", "fonctionnalite", "feature"],
        "market": ["marche", "market", "tam", "sam", "som", "segment", "clients potentiels"],
        "traction": ["traction", "utilisateurs", "users", "pilotes", "pilots", "retention", "croissance", "mrr", "arr", "nps", "conversion", "actifs"],
        "business_model": ["prix", "pricing", "abonnement", "revenue", "revenu", "cac", "ltv", "marge", "payback", "business model", "paie", "payent", "factur", "arpu", "par mois", "per month"],
        "team": ["equipe", "team", "fondateur", "founder", "cto", "expertise"],
        "ask": ["levee", "leve", "raising", "seed", "serie a", "runway", "financement", "ask"],
        "unique_insight": ["insight", "pourquoi maintenant", "why now", "contre-intuitif", "avantage", "moat", "brevet"],
    }
    covered: set[str] = set()
    for dim, keys in mapping.items():
        if any(k in folded for k in keys):
            covered.add(dim)
    if extract_metrics(text) and not covered:
        covered.add("traction")
    return covered


@dataclass
class GroundedRebound:
    ack: str
    critique: str
    next_question: str
    critical_points: list[str] = field(default_factory=list)
    advice: list[str] = field(default_factory=list)
    target_dimension: str | None = None
    engine: str = "grounded_heuristic"
    claims: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)

    @property
    def coach_reply(self) -> str:
        parts = [p for p in (self.ack, self.critique, self.next_question) if p]
        # Keep spoken reply tight: ack + question; critique stays in structured fields.
        if self.ack and self.next_question:
            return f"{self.ack} {self.next_question}".strip()
        return " ".join(parts).strip()

    def as_dict(self) -> dict:
        return {
            "ack": self.ack,
            "critique": self.critique,
            "next_question": self.next_question,
            "coach_reply": self.coach_reply,
            "critical_points": self.critical_points,
            "advice": self.advice,
            "target_dimension": self.target_dimension,
            "engine": self.engine,
            "claims": self.claims,
            "metrics": self.metrics,
            "missing_elements": [],
            "transcript_excerpt": (self.claims[0] if self.claims else "")[:280],
        }


def _pick_target_dimension(
    dimensions: dict[str, float],
    asked: set[str],
    covered: set[str],
    quality: dict,
) -> str | None:
    ranked = sorted(
        ((str(k), float(v or 0.0)) for k, v in (dimensions or {}).items()),
        key=lambda item: item[1],
    )
    # If the speaker just opened a dimension with incomplete proof, drill there first.
    priority_order = (
        "traction", "business_model", "ask", "market",
        "problem", "solution", "team", "unique_insight",
    )
    if quality.get("has_metric"):
        for dim in priority_order:
            if dim in covered and dim not in asked:
                return dim
        # Incomplete quantified answer (hedge/vague): deepen that dimension once more.
        if quality.get("vague_hits") or quality.get("hedge_hits"):
            for dim in priority_order:
                if dim in covered:
                    return dim
        if "traction" in covered:
            return "traction"

    # Prefer weak dimensions the speaker did NOT just cover.
    for dim, score in ranked:
        if score < 62 and dim not in asked and dim not in covered:
            return dim
    for dim, score in ranked:
        if score < 62 and dim not in asked:
            return dim
    if ranked:
        for dim, _ in ranked:
            if dim not in asked:
                return dim
        return ranked[0][0]
    return None


def _previous_question_dimension(previous_question: str | None) -> str | None:
    if not previous_question:
        return None
    folded = _fold(previous_question)
    clues = {
        "ask": ["montant", "levez", "raising", "runway", "jalon", "seed"],
        "traction": ["traction", "actif", "payant", "retention", "conversion", "pilote", "client"],
        "business_model": ["paie", "prix", "cac", "marge", "payback", "ltv", "pricing"],
        "market": ["tam", "sam", "som", "marche", "market", "bottom-up", "adressable"],
        "problem": ["probleme", "douleur", "persona", "pain"],
        "solution": ["mecanisme", "alternative", "10x", "solution"],
        "team": ["equipe", "team", "advantage", "fondateur"],
        "unique_insight": ["insight", "contre-intuitif", "pourquoi maintenant", "why now"],
    }
    for dim, keys in clues.items():
        if any(k in folded for k in keys):
            return dim
    return None


def _slot(dim: str, language: str) -> dict:
    pack = _DIM_SLOTS.get(dim) or _DIM_SLOTS["traction"]
    return pack.get(language) or pack["fr"]


def build_grounded_rebound(
    transcript: str,
    *,
    dimensions: dict[str, float] | None = None,
    asked_dimensions: list[str] | None = None,
    language: str = "fr",
    previous_question: str | None = None,
    fallback_feedback: dict | None = None,
) -> GroundedRebound:
    lang = _lang(language)
    text = str(transcript or "").strip()
    quality = detect_answer_quality(text)
    claims = extract_claim_snippets(text, max_snippets=1)
    metrics = quality["metrics"]
    covered = infer_covered_dimensions(text)
    asked = set(asked_dimensions or [])
    dims = dict(dimensions or {})
    prev_dim = _previous_question_dimension(previous_question)
    answered_prev = bool(prev_dim and (prev_dim in covered or (quality["has_metric"] and prev_dim in {"traction", "business_model", "ask", "market"})))
    target = _pick_target_dimension(dims, asked, covered, quality)
    # If they dodged the previous question, re-drill that dimension once.
    if prev_dim and not answered_prev and prev_dim not in covered:
        target = prev_dim
    slot = _slot(target or "traction", lang)
    metric_label = metrics[0] if metrics else ("ce chiffre" if lang == "fr" else "that number")

    # ── Acknowledgement ─────────────────────────────────────────────────────
    if metrics and claims:
        short_claim = claims[0]
        if len(short_claim) > 110:
            short_claim = short_claim[:107].rstrip() + "…"
        ack = (
            f"OK — j'ai noté {metrics[0]} (« {short_claim} »)."
            if lang == "fr"
            else f"Got it — I noted {metrics[0]} (“{short_claim}”)."
        )
    elif claims:
        short_claim = claims[0]
        if len(short_claim) > 110:
            short_claim = short_claim[:107].rstrip() + "…"
        ack = (
            f"OK — j'entends : « {short_claim} »."
            if lang == "fr"
            else f"Got it — I hear: “{short_claim}”."
        )
    elif quality["too_short"] and not quality["has_metric"]:
        ack = (
            "C'est trop court pour convaincre un jury exigeant."
            if lang == "fr"
            else "That is too short to convince a demanding jury."
        )
    else:
        ack = (
            "Merci, la direction est claire."
            if lang == "fr"
            else "Thanks, the direction is clear."
        )

    # ── Critique ────────────────────────────────────────────────────────────
    critiques: list[str] = []
    if prev_dim and not answered_prev:
        critiques.append(
            f"Tu n'as pas vraiment répondu sur « {prev_dim} » — recentrons."
            if lang == "fr"
            else f"You did not really answer “{prev_dim}” — let's refocus."
        )
    if quality["evasive"] or (quality["too_short"] and not quality["has_metric"]):
        critiques.append(
            "La réponse esquive : il manque un fait vérifiable."
            if lang == "fr"
            else "The answer dodges: a verifiable fact is missing."
        )
    if not quality["has_metric"]:
        critiques.append(
            f"Il manque encore {slot['need']}."
            if lang == "fr"
            else f"Still missing: {slot['need']}."
        )
    elif target in covered and target in {"traction", "business_model", "ask", "market"}:
        critiques.append(
            f"Le chiffre est là, mais pas encore opérationnel : {slot['need']}."
            if lang == "fr"
            else f"The number is there, but not yet operational: {slot['need']}."
        )
    elif target not in covered:
        critiques.append(
            f"Pour {target}, il manque {slot['need']}."
            if lang == "fr"
            else f"For {target}, still missing: {slot['need']}."
        )
    if quality["hedge_hits"] >= 2 or quality["vague_hits"] >= 2:
        critiques.append(
            "Le langage reste vague (« beaucoup », « bientôt ») — un investisseur va challenger ça."
            if lang == "fr"
            else "The language stays vague (“a lot”, “soon”) — an investor will challenge that."
        )
    if quality["filler_ratio"] >= 0.08:
        critiques.append(
            "Trop d'hésitations : ça affaiblit la conviction même si le fond est bon."
            if lang == "fr"
            else "Too many hesitations: it weakens conviction even when the content is fine."
        )
    if not critiques:
        critiques.append(
            f"Pour passer au niveau suivant, précise {slot['need']}."
            if lang == "fr"
            else f"To reach the next level, specify {slot['need']}."
        )
    critique = critiques[0]

    # ── Follow-up question ──────────────────────────────────────────────────
    use_metric_probe = (
        quality["has_metric"]
        and target in {"traction", "business_model", "ask", "market", "problem", "solution", "unique_insight"}
        and (target in covered or target == "traction")
    )
    if use_metric_probe:
        question = slot["probe_metric"].format(metric=metric_label)
    else:
        question = slot["q"].format(metric=metric_label)
    if previous_question and _fold(question) == _fold(previous_question):
        question = (
            f"Reformule avec un exemple client nommé et un chiffre daté — focus {target or 'traction'}."
            if lang == "fr"
            else f"Reframe with a named customer example and a dated metric — focus {target or 'traction'}."
        )

    # ── Critical points / advice ────────────────────────────────────────────
    critical_points = list((fallback_feedback or {}).get("critical_points") or [])[:1]
    advice = list((fallback_feedback or {}).get("concrete_advice") or [])[:1]
    critical_points = ([critique] + [c for c in critical_points if c != critique])[:2]
    if not advice:
        advice = [
            (
                "Structure : claim → preuve chiffrée → implication business, en moins de 20 secondes."
                if lang == "fr"
                else "Structure: claim → quantified proof → business implication, in under 20 seconds."
            )
        ]

    return GroundedRebound(
        ack=ack,
        critique=critique,
        next_question=question,
        critical_points=critical_points,
        advice=advice[:2],
        target_dimension=target,
        claims=claims,
        metrics=metrics,
    )
