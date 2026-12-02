"""
populate_raw_from_youtube.py — Full-Auto Machine mode
======================================================
Fully autonomous pipeline:

  1. Download video + audio (yt-dlp + ffmpeg, no API)
  2. Transcribe locally with Whisper (no API)
  3. Quality filter: reject low-speech / noisy audio automatically
  4. Auto-segment into 7 rhetorical phases using keyword-density scoring
  5. Auto-score from 3 objective signals:
       - Clarity   → Whisper avg_logprob (acoustic confidence)
       - Speech rate → words/minute (target 110–170 wpm)
       - Energy    → audio RMS amplitude
  6. Write .sample.json compatible with build_manifests / qa_manifests
  7. Batch-resilient loop: skip existing, catch per-URL errors, log all runs

Usage (500 URLs, no human intervention):
  python -m src.scripts.populate_raw_from_youtube \\
      --urls-file data/sources/youtube_urls.txt \\
      --vertical investor_pitch \\
      --whisper-model small \\
      --device auto
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import torch

try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    PYTTSX3_AVAILABLE = False

try:
    import edge_tts
    EDGE_TTS_AVAILABLE = True
except ImportError:
    EDGE_TTS_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except Exception:
    SENTENCE_TRANSFORMERS_AVAILABLE = False


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EDGE_TTS_LOCK = threading.Lock()

SEVEN_PHASES: list[str] = ["intro", "problem", "solution", "market", "team", "ask", "closing"]

# ---------------------------------------------------------------------------
# YC Substance scoring — 8 dimensions evaluated from transcript text
# Based on Y Combinator evaluation criteria (https://www.ycombinator.com/library)
# Each dimension: dict of group_name → list of (keyword, weight)
# ---------------------------------------------------------------------------
YC_CONTENT_KEYWORDS: dict[str, dict[str, list[tuple[str, float]]]] = {
    "problem": {
        "pain_statement": [
            ("problem", 2.0), ("pain point", 2.5), ("pain", 1.5), ("frustrating", 2.0),
            ("broken", 2.0), ("challenge", 1.5), ("struggle", 2.0), ("can't", 1.0),
            ("doesn't work", 2.0), ("inefficient", 2.0), ("waste", 1.5), ("cost us", 2.0),
            ("cost companies", 2.0), ("nobody", 2.0), ("no solution", 2.5), ("impossible", 1.5),
        ],
        "customer_specific": [
            ("small business", 2.0), ("enterprise", 1.5), ("startup", 1.0), ("developer", 1.5),
            ("doctor", 2.0), ("hospital", 2.0), ("retail", 1.5), ("logistics", 1.5),
            ("student", 1.5), ("patient", 2.0), ("employee", 1.5), ("consumer", 1.5),
        ],
    },
    "solution": {
        "differentiation": [
            ("10x", 3.0), ("only company", 3.0), ("first to", 2.5), ("unique", 2.0),
            ("patent", 3.0), ("proprietary", 2.5), ("unlike", 2.0), ("better than", 2.0),
            ("faster than", 2.0), ("no one else", 2.5), ("we are the only", 3.0),
            ("only thing we've tried", 2.5), ("only thing we have tried", 2.5),
        ],
        "clarity": [
            ("we built", 2.0), ("our product", 2.0), ("it works by", 2.5), ("the way it works", 2.0),
            ("platform", 1.5), ("software that", 2.0), ("tool that", 1.5), ("we automate", 2.0),
            ("we enable", 1.5), ("automatically", 1.5), ("in real time", 2.0),
            ("we are building", 2.0), ("helps", 1.2), ("solves this problem", 2.5),
        ],
    },
    "market": {
        "size_quantified": [
            ("billion", 2.5), ("trillion", 3.0), ("million dollar", 2.5), ("tam", 3.0),
            ("sam", 3.0), ("som", 3.0), ("market size", 2.5), ("addressable market", 2.5),
        ],
        "growth": [
            ("growing at", 2.5), ("cagr", 3.0), ("year over year", 2.0), ("annually", 1.5),
            ("fastest growing", 2.0), ("growing market", 2.0), ("will reach", 2.0),
        ],
    },
    "traction": {
        "revenue": [
            ("revenue", 2.5), ("mrr", 3.0), ("arr", 3.0), ("sales", 2.0), ("paying customers", 3.0),
            ("paying users", 2.5), ("annual revenue", 3.0), ("monthly revenue", 3.0),
        ],
        "users_growth": [
            ("users", 1.5), ("customers", 2.0), ("clients", 2.0), ("signups", 2.0),
            ("month over month", 3.0), ("week over week", 2.5), ("retention", 2.5),
            ("churn", 2.0), ("conversion rate", 2.5), ("downloads", 1.5), ("waitlist", 2.0),
            ("saved", 2.0), ("sessions", 1.5), ("active users", 2.5),
        ],
    },
    "business_model": {
        "revenue_model": [
            ("subscription", 2.5), ("saas", 2.5), ("freemium", 2.0), ("per seat", 2.0),
            ("we charge", 2.5), ("our pricing", 2.0), ("license fee", 2.0), ("transaction fee", 2.0),
            ("commission", 1.5), ("revenue model", 3.0), ("business model", 2.0),
        ],
        "unit_economics": [
            ("cac", 3.0), ("ltv", 3.0), ("unit economics", 3.0), ("gross margin", 2.5),
            ("payback period", 2.5), ("customer acquisition cost", 3.0), ("lifetime value", 2.5),
            ("margin", 2.0), ("profitable", 2.0), ("break even", 2.0),
            ("per user", 2.0), ("per month", 1.5), ("annual plan", 2.0), ("free trial", 1.5),
            ("pricing", 2.0), ("pay per", 2.0), ("api access", 1.5), ("enterprise plan", 2.0),
            ("pro plan", 1.5), ("we charge", 2.5), ("tier", 1.5), ("upsell", 2.0),
        ],
    },
    "team": {
        "expertise": [
            ("years of experience", 2.0), ("previously at", 2.5), ("worked at", 2.0),
            ("phd", 2.5), ("professor", 2.0), ("co-founded", 2.5), ("expert in", 2.0),
            ("background in", 1.5), ("domain expertise", 2.5), ("industry veteran", 2.5),
            ("former", 1.5), ("ex-", 1.5), ("built before", 2.5),
            ("software engineer", 2.0), ("software engineers", 2.0), ("founder", 1.5),
            ("i'm a", 1.5), ("i am a", 1.5), ("my background", 2.0), ("our team", 1.5),
            ("we are a team", 2.0), ("spent years", 2.0), ("researcher", 1.5),
            ("data scientist", 2.0), ("machine learning engineer", 2.5), ("built and sold", 3.0),
            ("serial entrepreneur", 2.5), ("cto", 2.0), ("ceo", 1.5), ("vp of", 2.0),
        ],
        "credibility": [
            ("google", 1.5), ("microsoft", 1.5), ("amazon", 1.5), ("meta", 1.5),
            ("stanford", 2.0), ("mit", 2.0), ("harvard", 2.0), ("y combinator", 3.0),
            ("ycombinator", 3.0), ("techstars", 2.0), ("sequoia", 2.0), ("accel", 2.0),
        ],
    },
    "ask": {
        "amount_clear": [
            ("we are raising", 3.0), ("raising", 2.0), ("seed round", 2.5), ("series a", 2.5),
            ("bridge round", 2.0), ("pre-seed", 2.0), ("investment of", 2.5), ("at a valuation", 2.5),
            ("we're looking for", 2.0), ("looking for investors", 2.5), ("invest in us", 2.5),
            ("seeking funding", 2.5), ("funding round", 2.0), ("closing a", 2.0),
        ],
        "use_of_funds": [
            ("use of funds", 3.0), ("to hire", 2.0), ("to build", 2.0), ("to expand", 2.0),
            ("runway", 2.5), ("18 months", 2.0), ("12 months", 1.5), ("milestone", 2.0),
            ("to reach", 1.5), ("to achieve", 1.5), ("to accelerate", 1.5),
            ("we'd love to", 1.5), ("join us", 1.5), ("partner with us", 2.0),
            ("we want to work with", 2.0), ("opportunity", 1.5), ("this is why we're here", 2.5),
            ("scale", 1.5), ("scale up", 2.0), ("grow our", 1.5), ("next 12 months", 2.0),
        ],
    },
    "unique_insight": {
        "insight": [
            ("we believe", 2.0), ("key insight", 2.5), ("we discovered", 2.5), ("we realized", 2.0),
            ("counterintuitive", 3.0), ("secret", 2.5), ("most people don't", 3.0),
            ("nobody realized", 3.0), ("unfair advantage", 3.0), ("moat", 2.5),
            ("we noticed", 2.0), ("we found that", 2.0), ("competitive advantage", 2.5),
            ("defensible", 2.5), ("data advantage", 3.0), ("network effect", 2.5),
            ("proprietary data", 3.0), ("game changer", 2.0), ("breakthrough", 2.0),
            ("nobody has", 2.5), ("no one has", 2.5), ("we're uniquely", 2.5),
            ("uniquely positioned", 3.0), ("better than anything", 2.5),
        ],
        "why_now": [
            ("why now", 2.5), ("right time", 2.0), ("recent breakthrough", 2.0), ("now possible", 2.5),
            ("thanks to ai", 2.0), ("thanks to", 1.5), ("inflection point", 2.5),
            ("paradigm shift", 2.0), ("structural change", 2.0), ("regulatory change", 2.0),
            ("powered by ai", 2.0), ("using ai", 1.5), ("machine learning", 1.5),
            ("large language model", 2.0), ("llm", 2.0), ("gpt", 1.5),
            ("until now", 2.0), ("just became possible", 2.5), ("new technology", 1.5),
            ("recent years", 1.5), ("the rise of", 2.0), ("enabled by", 1.5),
        ],
    },
}

# ---------------------------------------------------------------------------
# French equivalents for YC substance scoring (QVMA / French-language pitches)
# Same 8 dimensions, French keyword variants only — merged with EN at scoring time.
# ---------------------------------------------------------------------------
FR_YC_CONTENT_KEYWORDS: dict[str, dict[str, list[tuple[str, float]]]] = {
    "problem": {
        "douleur": [
            ("problème", 2.0), ("douleur", 2.5), ("défi", 1.5), ("difficulté", 1.5),
            ("inefficace", 1.5), ("frustrant", 1.5), ("perd du temps", 2.5),
            ("coûte", 1.5), ("obstacle", 1.5), ("frein", 1.5), ("problématique", 2.0),
        ],
        "specificity": [
            ("chaque année", 1.5), ("les entreprises perdent", 2.5), ("coûte en moyenne", 2.5),
            ("80% des", 2.0), ("la plupart des", 1.5), ("actuellement", 1.0),
            ("aujourd'hui", 1.0), ("concrètement", 1.5),
        ],
    },
    "solution": {
        "description": [
            ("solution", 2.0), ("nous avons créé", 2.5), ("nous développons", 2.0),
            ("notre produit", 2.0), ("notre plateforme", 2.0), ("notre application", 1.5),
            ("nous résolvons", 2.5), ("nous permettons", 1.5), ("permet de", 1.5),
            ("grâce à", 1.5), ("en utilisant", 1.0), ("nous proposons", 1.5),
        ],
        "differentiation": [
            ("nous sommes les seuls", 3.0), ("personne d'autre", 2.5), ("différent de", 2.0),
            ("contrairement à", 2.0), ("beaucoup plus", 1.5), ("10 fois", 2.5),
            ("dix fois", 2.5), ("révolutionnaire", 1.5), ("rupture", 2.0),
            ("nous construisons", 2.0), ("aide les", 1.5),
        ],
    },
    "market": {
        "size_quantified": [
            ("milliard", 2.5), ("milliards", 2.5), ("million d'euros", 2.5),
            ("taille du marché", 2.5), ("marché de", 2.0), ("tam", 3.0), ("sam", 3.0),
            ("marché adressable", 2.5), ("secteur en croissance", 2.0),
        ],
        "growth": [
            ("croît de", 2.5), ("cagr", 3.0), ("d'année en année", 2.0),
            ("croissance annuelle", 2.5), ("marché en forte croissance", 2.5),
            ("atteindra", 2.0), ("d'ici", 1.5),
        ],
    },
    "traction": {
        "revenue": [
            ("chiffre d'affaires", 2.5), ("revenus", 2.5), ("mrr", 3.0), ("arr", 3.0),
            ("ventes", 2.0), ("clients payants", 3.0), ("revenu mensuel", 3.0),
        ],
        "users_growth": [
            ("utilisateurs", 1.5), ("clients", 2.0), ("inscrits", 2.0),
            ("mois après mois", 3.0), ("semaine après semaine", 2.5), ("retention", 2.0),
            ("taux de conversion", 2.5), ("téléchargements", 1.5), ("liste d'attente", 2.0),
            ("actifs", 1.5), ("utilisateurs actifs", 2.5), ("croissance de", 2.0),
        ],
    },
    "business_model": {
        "revenue_model": [
            ("abonnement", 2.5), ("saas", 2.5), ("freemium", 2.0), ("par siège", 2.0),
            ("nous facturons", 2.5), ("notre tarification", 2.0), ("licence", 2.0),
            ("commission", 1.5), ("modèle économique", 3.0), ("modèle de revenus", 3.0),
        ],
        "unit_economics": [
            ("cac", 3.0), ("ltv", 3.0), ("économie unitaire", 3.0), ("marge brute", 2.5),
            ("période de remboursement", 2.5), ("coût d'acquisition", 3.0), ("valeur vie client", 2.5),
            ("marge", 2.0), ("rentable", 2.0), ("point mort", 2.0),
            ("par utilisateur", 2.0), ("par mois", 1.5), ("essai gratuit", 1.5),
        ],
    },
    "team": {
        "expertise": [
            ("ans d'expérience", 2.0), ("anciennement chez", 2.5), ("travaillé chez", 2.0),
            ("doctorat", 2.5), ("professeur", 2.0), ("cofondé", 2.5), ("expert en", 2.0),
            ("spécialiste de", 2.0), ("background en", 1.5), ("notre équipe", 1.5),
            ("ingénieur logiciel", 2.0), ("fondateur", 1.5), ("cofondateur", 2.0),
            ("nous sommes une équipe", 2.0), ("ancien", 1.5), ("ex-", 1.5),
        ],
        "credibility": [
            ("google", 1.5), ("microsoft", 1.5), ("amazon", 1.5), ("meta", 1.5),
            ("polytechnique", 2.5), ("hec", 2.0), ("centrale", 2.0), ("ena", 2.0),
            ("y combinator", 3.0), ("station f", 2.0), ("bpifrance", 2.0),
        ],
    },
    "ask": {
        "amount_clear": [
            ("nous levons", 3.0), ("levée de fonds", 2.5), ("tour de table", 2.5),
            ("seed", 2.0), ("série a", 2.5), ("investissement de", 2.5),
            ("nous recherchons", 2.0), ("cherchons des investisseurs", 2.5),
            ("valeur pré-money", 2.5), ("nous souhaitons lever", 2.5),
        ],
        "use_of_funds": [
            ("utilisation des fonds", 3.0), ("pour recruter", 2.0), ("pour développer", 2.0),
            ("pour accélérer", 2.0), ("trésorerie", 2.5), ("18 mois", 2.0),
            ("jalons", 2.0), ("pour atteindre", 1.5), ("rejoignez-nous", 1.5),
            ("partnariez avec nous", 2.0), ("nous voulons travailler avec", 2.0),
        ],
    },
    "unique_insight": {
        "insight": [
            ("nous croyons que", 2.0), ("insight clé", 2.5), ("nous avons découvert", 2.5),
            ("nous avons réalisé", 2.0), ("contre-intuitif", 3.0), ("secret", 2.5),
            ("la plupart des gens ne savent pas", 3.0), ("avantage unique", 3.0),
            ("avantage concurrentiel", 2.5), ("défendable", 2.5), ("effet réseau", 2.5),
            ("données propriétaires", 3.0), ("barrière à l'entrée", 2.5),
            ("uniquement positionnés", 3.0), ("personne d'autre ne peut", 2.5),
        ],
        "why_now": [
            ("pourquoi maintenant", 2.5), ("le bon moment", 2.0), ("récente avancée", 2.0),
            ("maintenant possible", 2.5), ("grâce à l'ia", 2.0), ("grâce à", 1.5),
            ("point d'inflexion", 2.5), ("changement structurel", 2.0),
            ("changement réglementaire", 2.0), ("propulsé par l'ia", 2.0),
            ("intelligence artificielle", 1.5), ("devenu possible", 2.5),
        ],
    },
}

# ---------------------------------------------------------------------------
# Training ground-truth detection from video provenance
# ---------------------------------------------------------------------------

_LABEL_OUTCOME_MAP: dict[str, str] = {
    "yc_accepted":       "funding_pass",
    "shark_tank_deal":   "funding_pass",
    "qvma_deal":         "funding_pass",
    "dragons_den_deal":  "funding_pass",
    "investor_rejection":"rejection",
}

def _detect_training_label(title: str, channel: str) -> str | None:
    """Infer ground-truth investment outcome from video title/channel.

    Returns one of: 'yc_accepted', 'shark_tank_deal', 'qvma_deal',
    'dragons_den_deal', 'investor_rejection', or None (unknown).

    Logic:
      - YC Demo Day  → always accepted (Demo Day comes AFTER acceptance)
      - Shark Tank / Dragons' Den title includes 'deal' → funded
      - QVMA title includes 'investit' / 'accord' → funded
    """
    t = title.lower()
    c = channel.lower()

    # YC Demo Day: any video explicitly from a YC batch demo day
    if any(kw in t or kw in c for kw in ["demo day", "y combinator", "ycombinator", "yc demo"]):
        if any(kw in t or kw in c for kw in [
            "demo day", "yc w", "yc s", "yc batch",
            "y combinator demo", "ycombinator demo",
        ]):
            return "yc_accepted"

    # Shark Tank: title explicitly references a funded outcome
    if any(kw in t for kw in ["shark tank"]) and any(kw in t for kw in [
        "deal", "invested", "pitch wins", "secures deal", "gets deal",
        "best deal", "biggest deal", "made a deal",
    ]):
        return "shark_tank_deal"

    # QVMA — French show; acceptance phrase in title
    if any(kw in t for kw in [
        "qui veut être mon associé", "qui veut etre mon associe", "qvma"
    ]) and any(kw in t for kw in [
        "investit", "accord", "prend", "accepté", "participe", "entre au capital",
    ]):
        return "qvma_deal"

    # Dragons' Den: title includes deal signal
    if any(kw in t or kw in c for kw in ["dragons den", "dragon's den"]) and any(
        kw in t for kw in ["deal", "investment", "invested", "secures"]
    ):
        return "dragons_den_deal"

    return None


# Labels and French descriptions for each YC dimension
YC_DIMENSION_LABELS: dict[str, str] = {
    "problem":         "Problème client clair",
    "solution":        "Solution différenciée",
    "market":          "Taille de marché",
    "traction":        "Traction / preuves",
    "business_model":  "Modèle économique",
    "team":            "Équipe & crédibilité",
    "ask":             "Ask & usage des fonds",
    "unique_insight":  "Insight unique / Why Now",
}

# Each phase: list of (keyword, weight) – heavier weights win during density scoring
PHASE_KEYWORDS: dict[str, list[tuple[str, float]]] = {
    "intro": [
        ("hello", 1.0), ("hi ", 1.0), ("good morning", 1.5), ("good afternoon", 1.5),
        ("my name is", 2.0), ("we are", 1.5), ("i am", 1.0), ("today i", 1.0),
        ("today we", 1.0), ("let me introduce", 2.0), ("thank you for having", 1.5),
    ],
    "problem": [
        ("problem", 2.0), ("pain point", 2.5), ("challenge", 1.5), ("struggle", 1.5),
        ("issue", 1.0), ("broken", 1.5), ("inefficient", 1.5), ("frustrated", 1.5),
        ("waste", 1.0), ("cost companies", 2.0), ("currently", 1.0), ("today most", 1.5),
    ],
    "solution": [
        ("solution", 2.0), ("we built", 2.5), ("we created", 2.0), ("our product", 2.0),
        ("our platform", 2.0), ("our app", 1.5), ("we solve", 2.0), ("introducing", 2.0),
        ("allows you", 1.5), ("enables", 1.5), ("software", 1.0), ("technology", 1.0),
    ],
    "market": [
        ("market", 2.0), ("tam", 2.5), ("sam", 2.5), ("som", 2.5), ("billion dollar", 2.0),
        ("trillion", 2.0), ("opportunity", 1.5), ("industry", 1.5), ("sector", 1.5),
        ("addressable", 2.0), ("growing at", 1.5), ("market size", 2.0),
    ],
    "team": [
        ("our team", 2.5), ("my co-founder", 2.5), ("years of experience", 2.0),
        ("previously at", 2.0), ("worked at", 1.5), ("cto", 2.0), ("ceo", 2.0),
        ("phd", 1.5), ("engineer", 1.0), ("expert", 1.0), ("background in", 1.5),
    ],
    "ask": [
        ("raising", 2.5), ("we are raising", 3.0), ("seed round", 2.5), ("series a", 2.5),
        ("investment", 2.0), ("funding", 2.0), ("million", 1.5), ("looking for", 1.5),
        ("we need", 1.5), ("use of funds", 2.5), ("runway", 2.0), ("valuation", 2.0),
    ],
    "closing": [
        ("thank you", 2.0), ("thanks", 1.5), ("questions", 2.0), ("happy to answer", 2.5),
        ("any questions", 2.5), ("in conclusion", 2.0), ("to summarize", 2.0),
        ("join us", 1.5), ("contact", 1.5), ("visit our website", 1.5),
    ],
}

# Quality thresholds
MIN_WORDS_DEFAULT        = 50     # fewer → reject (no speech / music only)
MAX_NO_SPEECH_PROB       = 0.60   # Whisper no_speech_prob mean above → reject
MIN_AVG_LOGPROB          = -1.10  # Whisper avg_logprob mean below → reject (noisy)
MIN_SPEECH_RATIO         = 0.25   # speech_seconds / total_seconds below → reject
MIN_DURATION_SEC_DEFAULT = 120    # auto-curation lower bound (2 min)
MAX_DURATION_SEC_DEFAULT = 900    # auto-curation upper bound (15 min)
MIN_VIEWS_DEFAULT        = 1000   # auto-curation popularity floor
MIN_FREE_GB_DEFAULT      = 5.0    # storage safety guard
VOICE_PROFILE_PATH       = Path("data/assets/voice_profile.json")
VOICE_PRESETS_PATH       = Path("data/assets/voice_presets.json")
SOURCE_PRESETS_PATH      = Path("data/sources/source_presets.json")
CALIBRATED_WEIGHTS_PATH  = Path("data/assets/calibrated_accelerator_weights.json")
ACTIVE_DIMS_PATH         = Path("data/assets/active_yc_dimensions.json")
TARGET_TTS_WPM           = 155.0
DEFAULT_EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_SOURCE_PRESETS: dict[str, dict[str, Any]] = {
    "yc": {
        "description": "Y Combinator Demo Day pitches — accepted companies (Demo Day = post-acceptance)",
        "queries": [
            "Y Combinator demo day startup pitch",
            "YC demo day founder pitch 2024",
            "YC demo day founder pitch 2023",
            "Y Combinator batch demo day presentation",
            "YC W24 startup demo day pitch",
            "YC S23 startup demo day pitch",
            "YC W23 startup demo day pitch",
            "Y Combinator startup pitch funded",
        ],
    },
    "shark_tank": {
        "description": "Shark Tank / Dragons' Den — pitches where investor made a deal",
        "queries": [
            "Shark Tank entrepreneur gets deal",
            "Shark Tank startup secures investment deal",
            "Shark Tank best deal pitch",
            "Shark Tank startup pitch deal made",
            "Dragons Den entrepreneur gets investment deal",
            "Dragons Den startup deal made pitch",
        ],
    },
    "qvma": {
        "description": "Qui veut être mon associé — pitchs où un investisseur a investi",
        "queries": [
            "Qui veut être mon associé startup investit",
            "Qui veut etre mon associe accord startup",
            "QVMA pitch startup accord investisseur",
            "qui veut être mon associé meilleur pitch accepté",
            "qui veut être mon associé entre au capital",
        ],
    },
    "a16z": {
        "description": "a16z / Andreessen Horowitz founder pitch feedback and funded startups",
        "queries": [
            "a16z startup pitch founder demo",
            "Andreessen Horowitz funded startup founder pitch",
            "a16z speedrun pitch feedback funded",
            "a16z portfolio company pitch presentation",
        ],
    },
    "dragons_den": {
        "description": "Dragons' Den — pitches where dragons invested",
        "queries": [
            "Dragons Den startup pitch gets deal",
            "Dragons Den investor accepts deal made",
            "Dragons Den entrepreneur pitch secures investment",
            "Dragon's Den best deals startup",
        ],
    },
    "pitch_competitions": {
        "description": "Startup pitch competitions — winning pitches (TechCrunch Disrupt, Slush, etc.)",
        "queries": [
            "TechCrunch Disrupt Battlefield startup pitch winner",
            "Slush startup pitch competition winner",
            "Web Summit startup pitch competition finalist",
            "startup pitch competition winner 2023",
            "startup pitch competition winner 2024",
        ],
    },
    "coach_train_mix": {
        "description": "Full training corpus: YC Demo Day + Shark Tank deals + QVMA deals + a16z + Dragons' Den + pitch competitions",
        "includes": ["yc", "shark_tank", "qvma", "a16z", "dragons_den", "pitch_competitions"],
        "queries": [
            "startup investor pitch funded demo day",
            "founder pitch demo day best presentation",
            "tech startup pitch investors deal",
            "startup pitch contest winner presentation",
            "qui veut etre mon associe accord investisseur",
        ],
    },
}

DEFAULT_VOICE_PRESETS: dict[str, dict[str, Any]] = {
    "fr_female_coach": {
        "label": "Coach FR Femme",
        "description": "Voix féminine francophone pour feedback coach",
        "tts_locale": "fr-FR",
        "tts_gender": "female",
        "coqui_language": "fr",
    },
    "fr_male_coach": {
        "label": "Coach FR Homme",
        "description": "Voix masculine francophone pour feedback coach",
        "tts_locale": "fr-FR",
        "tts_gender": "male",
        "coqui_language": "fr",
    },
    "en_female_coach": {
        "label": "Coach EN Female",
        "description": "English female coach voice",
        "tts_locale": "en-US",
        "tts_gender": "female",
        "coqui_language": "en",
    },
    "en_male_coach": {
        "label": "Coach EN Male",
        "description": "English male coach voice",
        "tts_locale": "en-US",
        "tts_gender": "male",
        "coqui_language": "en",
    },
}

YC_SYSTEM_PROMPT = (
    "You are a strict Y Combinator-style pitch reviewer. "
    "Evaluate: problem clarity, market size, traction evidence, and team credibility. "
    "Return concise JSON with keys: critical_points (3 strings), concrete_advice (2 strings)."
)

ACCELERATOR_RUBRIC_WEIGHTS: dict[str, dict[str, float]] = {
    "yc": {
        "problem": 0.18,
        "solution": 0.15,
        "market": 0.12,
        "traction": 0.20,
        "business_model": 0.10,
        "team": 0.10,
        "ask": 0.08,
        "unique_insight": 0.07,
    },
    "techstars": {
        "team": 0.20,
        "traction": 0.18,
        "market": 0.14,
        "solution": 0.12,
        "business_model": 0.12,
        "problem": 0.10,
        "ask": 0.07,
        "unique_insight": 0.07,
    },
    "500_global": {
        "traction": 0.22,
        "market": 0.18,
        "business_model": 0.14,
        "solution": 0.12,
        "problem": 0.10,
        "team": 0.10,
        "ask": 0.07,
        "unique_insight": 0.07,
    },
    "seedcamp": {
        "team": 0.20,
        "market": 0.16,
        "unique_insight": 0.14,
        "solution": 0.14,
        "problem": 0.12,
        "traction": 0.10,
        "business_model": 0.08,
        "ask": 0.06,
    },
}



# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class QualityReport:
    passed: bool
    reason: str
    words: int
    wpm: float
    avg_no_speech_prob: float
    avg_logprob: float
    speech_ratio: float


@dataclass
class AutoScores:
    clarity: float        # 0–100 from Whisper acoustic confidence
    speech_rate: float    # 0–100 from WPM target range
    energy: float         # 0–100 from audio RMS amplitude
    structure: float      # 0–100 from phase coverage
    confidence: float     # 0–100 composite


@dataclass
class ContentScores:
    """YC-inspired substance scores derived from transcript text analysis."""
    problem: float          # Is the customer pain clear and specific?
    solution: float         # Is the solution differentiated / 10x?
    market: float           # Is market size quantified?
    traction: float         # Revenue / users / growth with real numbers?
    business_model: float   # Revenue model + unit economics clarity?
    team: float             # Team expertise and credibility signals?
    ask: float              # Clear ask amount + use of funds?
    unique_insight: float   # Unique insight / Why Now argument?
    substance_score: float  # Weighted overall substance (0–100)
    evidence: dict[str, list[str]]  # matched keywords per dimension


@dataclass
class PipelineResult:
    url: str
    sample_id: str
    sample_path: Path
    status: str           # "ok" | "skipped" | "rejected" | "error"
    reason: str = ""


@dataclass
class BatchLog:
    results: list[dict[str, Any]] = field(default_factory=list)

    def append(self, result: PipelineResult) -> None:
        self.results.append({
            "url": result.url,
            "sample_id": result.sample_id,
            "status": result.status,
            "reason": result.reason,
            "sample_path": str(result.sample_path),
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })

    def write(self, log_path: Path) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as f:
            for entry in self.results:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _slugify(text: str, max_len: int = 48) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return (clean or "unknown")[:max_len]


def _safe_rel(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except Exception:
        return path.as_posix()


def _word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text, flags=re.IGNORECASE))


def _collect_urls(urls_file: str | None, urls: list[str]) -> list[str]:
    collected: list[str] = []
    if urls_file:
        p = Path(urls_file)
        if not p.exists():
            raise FileNotFoundError(f"URLs file not found: {p}")
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                v = line.strip()
                if v and not v.startswith("#"):
                    collected.append(v)
    collected.extend(u.strip() for u in urls if u.strip())
    def _normalize_input_url(value: str) -> str:
        raw = value.strip()
        if not raw:
            return raw

        # Bare YouTube video ID
        if re.fullmatch(r"[A-Za-z0-9_-]{11}", raw):
            return f"https://www.youtube.com/watch?v={raw}"

        # URL variants (youtube, youtu.be, shorts) -> canonical watch URL
        extracted_id = _extract_youtube_id(raw)
        if extracted_id and re.fullmatch(r"[A-Za-z0-9_-]{6,}", extracted_id):
            return f"https://www.youtube.com/watch?v={extracted_id}"

        return raw

    normalized = [_normalize_input_url(u) for u in collected if u.strip()]

    seen: set[str] = set()
    dedup: list[str] = []
    for u in normalized:
        if u not in seen:
            seen.add(u)
            dedup.append(u)
    return dedup


def _load_named_config(path: Path, defaults: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    try:
        if path.exists():
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                merged = {**defaults}
                for key, value in loaded.items():
                    if isinstance(key, str) and isinstance(value, dict):
                        merged[key] = {**defaults.get(key, {}), **value}
                return merged
    except Exception:
        pass
    return defaults.copy()


def _expand_source_presets(
    preset_names: list[str],
    presets: dict[str, dict[str, Any]],
    seen: set[str] | None = None,
) -> list[str]:
    seen = seen or set()
    queries: list[str] = []

    for name in preset_names:
        if name in seen:
            continue
        cfg = presets.get(name)
        if not cfg:
            raise ValueError(
                f"Unknown source preset: {name}. Available: {', '.join(sorted(presets))}"
            )
        seen.add(name)
        includes = [str(v) for v in cfg.get("includes", []) if str(v).strip()]
        if includes:
            queries.extend(_expand_source_presets(includes, presets, seen))
        queries.extend(str(v).strip() for v in cfg.get("queries", []) if str(v).strip())

    dedup: list[str] = []
    used: set[str] = set()
    for query in queries:
        if query not in used:
            used.add(query)
            dedup.append(query)
    return dedup


def _resolve_voice_config(
    voice_preset: str | None,
    tts_voice_name: str | None,
    tts_gender: str | None,
    tts_locale: str | None,
    piper_model_path: str | None,
    coqui_speaker_wav: str | None,
    coqui_language: str,
) -> dict[str, Any]:
    presets = _load_named_config(VOICE_PRESETS_PATH, DEFAULT_VOICE_PRESETS)
    cfg: dict[str, Any] = {
        "voice_preset": voice_preset,
        "tts_voice_name": tts_voice_name,
        "tts_gender": tts_gender,
        "tts_locale": tts_locale,
        "piper_model_path": piper_model_path,
        "coqui_speaker_wav": coqui_speaker_wav,
        "coqui_language": coqui_language,
    }

    if voice_preset:
        preset = presets.get(voice_preset)
        if not preset:
            raise ValueError(
                f"Unknown voice preset: {voice_preset}. Available: {', '.join(sorted(presets))}"
            )
        for key in [
            "tts_voice_name",
            "tts_gender",
            "tts_locale",
            "piper_model_path",
            "coqui_speaker_wav",
            "coqui_language",
        ]:
            if not cfg.get(key) and preset.get(key):
                cfg[key] = preset.get(key)
        cfg["voice_label"] = preset.get("label", voice_preset)
        cfg["voice_description"] = preset.get("description", "")
    else:
        cfg["voice_label"] = tts_voice_name or "default"
        cfg["voice_description"] = ""

    return cfg


def _resolve_coqui_python_cmd(coqui_python_cmd: str | None) -> str:
    value = str(coqui_python_cmd or "").strip()
    if value and value.lower() != "python":
        return value

    candidates = [
        PROJECT_ROOT / ".venv311" / "Scripts" / "python.exe",
        PROJECT_ROOT / ".venv311" / "bin" / "python",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return value or "python"


def _resolve_ollama_cmd() -> str:
    env_cmd = str(os.environ.get("OLLAMA_EXE", "")).strip()
    if env_cmd and Path(env_cmd).exists():
        return env_cmd

    on_path = shutil.which("ollama")
    if on_path:
        return on_path

    candidates = [
        Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe",
        Path("C:/Program Files/Ollama/ollama.exe"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return "ollama"


@lru_cache(maxsize=1)
def _load_active_dimensions_runtime() -> set[str] | None:
    path = PROJECT_ROOT / ACTIVE_DIMS_PATH
    try:
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            dims = payload.get("active_dimensions") or []
            valid = {
                d
                for d in dims
                if d in {
                    "problem",
                    "solution",
                    "market",
                    "traction",
                    "business_model",
                    "team",
                    "ask",
                    "unique_insight",
                }
            }
            return valid or None
    except Exception:
        pass
    return None


@lru_cache(maxsize=1)
def _load_calibrated_yc_weights_runtime() -> dict[str, float] | None:
    path = PROJECT_ROOT / CALIBRATED_WEIGHTS_PATH
    try:
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            weights = payload.get("weights") or {}
            cleaned: dict[str, float] = {}
            total = 0.0
            for key, value in weights.items():
                if key in {
                    "problem",
                    "solution",
                    "market",
                    "traction",
                    "business_model",
                    "team",
                    "ask",
                    "unique_insight",
                }:
                    w = max(0.0, float(value))
                    cleaned[key] = w
                    total += w
            if total > 0.0:
                return {k: (v / total) for k, v in cleaned.items()}
    except Exception:
        pass
    return None


@lru_cache(maxsize=1)
def _load_embedding_model() -> Any | None:
    if not SENTENCE_TRANSFORMERS_AVAILABLE:
        return None
    model_name = str(os.environ.get("CONTENT_EMBED_MODEL", DEFAULT_EMBED_MODEL_NAME)).strip() or DEFAULT_EMBED_MODEL_NAME
    local_only = str(os.environ.get("CONTENT_EMBED_LOCAL_ONLY", "0")).strip().lower() in {"1", "true", "yes"}
    try:
        return SentenceTransformer(model_name, local_files_only=local_only)
    except Exception:
        return None


def _embedding_dimension_scores(transcript_text: str) -> dict[str, float] | None:
    model = _load_embedding_model()
    if model is None:
        return None

    prototypes = {
        "problem": "Customer pain is clear, concrete, frequent, and expensive to ignore.",
        "solution": "The product solves the problem in a differentiated and defensible way.",
        "market": "Market size is quantified with TAM SAM SOM and growth assumptions.",
        "traction": "Real traction with users, revenue, growth, retention, and proof of demand.",
        "business_model": "Business model and pricing are explicit with credible unit economics.",
        "team": "Team has domain expertise, execution track record, and founder-market fit.",
        "ask": "Fundraising ask is specific with amount, use of funds, and milestones.",
        "unique_insight": "Unique insight, why now, and unfair advantage are clearly articulated.",
    }
    try:
        texts = [transcript_text] + [prototypes[k] for k in prototypes]
        emb = model.encode(texts, convert_to_tensor=True, normalize_embeddings=True)
        anchor = emb[0]
        proto = emb[1:]
        sim = torch.nn.functional.cosine_similarity(anchor.unsqueeze(0), proto, dim=1)
        out: dict[str, float] = {}
        for idx, dim in enumerate(prototypes.keys()):
            val = float(sim[idx])
            # Map cosine [-1,1] -> [0,100], clamp to keep stable scores.
            score = max(0.0, min(100.0, (val + 1.0) * 50.0))
            out[dim] = round(score, 1)
        return out
    except Exception:
        return None


def _resolve_piper_model_path(piper_model_path: str | None) -> str | None:
    configured = str(piper_model_path or "").strip()
    if configured and Path(configured).exists():
        return configured

    env_path = str(os.environ.get("PIPER_MODEL_PATH", "")).strip()
    if env_path and Path(env_path).exists():
        return env_path

    candidates = [
        PROJECT_ROOT / "data" / "models" / "piper" / "fr_FR-siwis-medium.onnx",
        PROJECT_ROOT / "data" / "models" / "piper" / "fr_FR-siwis-medium" / "fr_FR-siwis-medium.onnx",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


def _normalize_voice_languages(languages: Any) -> list[str]:
    normalized: list[str] = []
    if not languages:
        return normalized
    for language in languages:
        value = language
        if isinstance(value, bytes):
            try:
                value = value.decode("utf-8", errors="ignore")
            except Exception:
                value = str(value)
        value = str(value).replace("\x05", "").replace("_", "-").strip().lower()
        if value:
            normalized.append(value)
    return normalized


def _select_pyttsx3_voice(
    engine: Any,
    voice_name: str | None,
    voice_gender: str | None,
    voice_locale: str | None,
) -> str | None:
    try:
        voices = engine.getProperty("voices") or []
    except Exception:
        return None

    name_hint = (voice_name or "").strip().lower()
    gender_hint = (voice_gender or "").strip().lower()
    locale_hint = (voice_locale or "").strip().lower()

    best_voice = None
    best_score = -1

    for voice in voices:
        hay = f"{getattr(voice, 'id', '')} {getattr(voice, 'name', '')}".lower()
        score = 0

        if name_hint and name_hint in hay:
            score += 10
        elif name_hint:
            continue

        langs = _normalize_voice_languages(getattr(voice, "languages", []))
        if locale_hint:
            if any(lang.startswith(locale_hint) or locale_hint.startswith(lang) for lang in langs):
                score += 4
            elif langs:
                score -= 2

        gender_value = str(getattr(voice, "gender", "")).lower()
        if gender_hint:
            if gender_hint in gender_value or gender_hint in hay:
                score += 4
            elif gender_value:
                score -= 1

        if score > best_score:
            best_score = score
            best_voice = voice

    if best_voice is None:
        return None

    try:
        engine.setProperty("voice", best_voice.id)
    except Exception:
        return None

    return str(getattr(best_voice, "name", getattr(best_voice, "id", "")))


def _extract_youtube_id(url: str) -> str | None:
    patterns = [
        r"v=([A-Za-z0-9_-]{6,})",
        r"youtu\.be/([A-Za-z0-9_-]{6,})",
        r"shorts/([A-Za-z0-9_-]{6,})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def _discover_urls(
    search_query: str,
    limit: int,
    min_duration_sec: int,
    max_duration_sec: int,
    min_views: int,
) -> list[str]:
    import yt_dlp

    if limit <= 0:
        return []

    query = f"ytsearch{limit}:{search_query}"
    opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "skip_download": True,
        "extractor_args": {
            "youtube": {
                "search_sort": ["video_date"],
            }
        },
    }

    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(query, download=False)

    entries = info.get("entries", []) if isinstance(info, dict) else []
    curated: list[str] = []

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        duration = int(entry.get("duration") or 0)
        views = int(entry.get("view_count") or 0)
        video_id = entry.get("id")
        if not video_id:
            continue

        if duration < min_duration_sec or duration > max_duration_sec:
            continue
        if views < min_views:
            continue

        curated.append(f"https://www.youtube.com/watch?v={video_id}")

    return curated


# ---------------------------------------------------------------------------
# Download helpers (yt-dlp)
# ---------------------------------------------------------------------------

def _get_yt_info(url: str) -> dict[str, Any]:
    import yt_dlp
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "noplaylist": True}) as ydl:
        return ydl.extract_info(url, download=False)


def _download_video(url: str, out_stem: Path, ffmpeg_exe: str) -> Path:
    import yt_dlp
    opts = {
        "format": "bestvideo[ext=mp4]/bestvideo",
        "outtmpl": str(out_stem) + ".%(ext)s",
        "noplaylist": True, "quiet": True, "no_warnings": True,
        "ffmpeg_location": _ffmpeg_location_arg(ffmpeg_exe),
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    candidates = sorted(out_stem.parent.glob(f"{out_stem.name}.*"))
    if not candidates:
        raise RuntimeError(f"Video download failed for {url}")
    return candidates[0]


def _ffmpeg_location_arg(ffmpeg_exe: str) -> str:
    p = Path(ffmpeg_exe)
    if p.exists() and p.is_file():
        return str(p.parent)
    return ffmpeg_exe


def _ensure_ffmpeg_on_path(ffmpeg_exe: str) -> None:
    p = Path(ffmpeg_exe)
    if not (p.exists() and p.is_file()):
        return
    ffmpeg_dir = str(p.parent)
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    if ffmpeg_dir not in path_parts:
        os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")


def _resolve_ffmpeg_exe(ffmpeg_exe: str) -> str:
    """Resolve ffmpeg executable robustly (PATH command, absolute path, Winget install)."""
    p = Path(ffmpeg_exe)
    if p.exists() and p.is_file():
        return str(p)

    cmd = shutil.which(ffmpeg_exe)
    if cmd:
        return cmd

    if os.name == "nt" and ffmpeg_exe.lower() == "ffmpeg":
        localappdata = os.environ.get("LOCALAPPDATA")
        if localappdata:
            winget_root = Path(localappdata) / "Microsoft" / "WinGet" / "Packages"
            if winget_root.exists():
                candidates = sorted(winget_root.glob("Gyan.FFmpeg*"), reverse=True)
                for base in candidates:
                    exe = next(base.rglob("ffmpeg.exe"), None)
                    if exe and exe.exists():
                        return str(exe)

    return ffmpeg_exe


def _download_audio_wav(url: str, out_stem: Path, sample_rate: int, ffmpeg_exe: str) -> Path:
    import yt_dlp
    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(out_stem) + ".%(ext)s",
        "noplaylist": True, "quiet": True, "no_warnings": True,
        "ffmpeg_location": _ffmpeg_location_arg(ffmpeg_exe),
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
        "postprocessor_args": ["-ar", str(sample_rate), "-ac", "1"],
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    wav_path = out_stem.parent / f"{out_stem.name}.wav"
    if not wav_path.exists():
        raise RuntimeError(f"Audio WAV conversion failed for {url}")
    return wav_path


# ---------------------------------------------------------------------------
# ASR helpers (Whisper / Faster-Whisper)
# ---------------------------------------------------------------------------

def _load_asr_model(model_name: str, device: str, asr_engine: str, asr_compute_type: str) -> dict[str, Any]:
    if asr_engine == "faster-whisper":
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper not installed. Run: pip install faster-whisper"
            ) from exc

        compute_type = asr_compute_type
        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"

        fw_model = WhisperModel(
            model_name,
            device=("cuda" if device == "cuda" else "cpu"),
            compute_type=compute_type,
        )
        return {
            "engine": "faster-whisper",
            "model": fw_model,
            "compute_type": compute_type,
        }

    import whisper

    return {
        "engine": "whisper",
        "model": whisper.load_model(model_name, device=device),
        "compute_type": "native",
    }


def _transcribe(
    asr_bundle: dict[str, Any],
    audio_path: Path,
    language: str | None,
    asr_beam_size: int,
    asr_vad_filter: bool,
) -> dict[str, Any]:
    engine = asr_bundle.get("engine")
    model = asr_bundle.get("model")

    if engine == "faster-whisper":
        kwargs: dict[str, Any] = {
            "beam_size": asr_beam_size,
            "vad_filter": asr_vad_filter,
        }
        if language:
            kwargs["language"] = language

        segments, info = model.transcribe(str(audio_path), **kwargs)
        normalized_segments: list[dict[str, Any]] = []
        text_parts: list[str] = []

        for idx, seg in enumerate(segments):
            seg_text = (getattr(seg, "text", "") or "").strip()
            if seg_text:
                text_parts.append(seg_text)
            normalized_segments.append(
                {
                    "id": idx,
                    "start": float(getattr(seg, "start", 0.0) or 0.0),
                    "end": float(getattr(seg, "end", 0.0) or 0.0),
                    "text": seg_text,
                    "avg_logprob": float(getattr(seg, "avg_logprob", -0.3) or -0.3),
                    "no_speech_prob": float(getattr(seg, "no_speech_prob", 0.0) or 0.0),
                }
            )

        return {
            "text": " ".join(text_parts).strip(),
            "segments": normalized_segments,
            "language": getattr(info, "language", None) or language,
        }

    kwargs = {
        "task": "transcribe",
        "verbose": False,
        "word_timestamps": False,
        "beam_size": asr_beam_size,
    }
    if language:
        kwargs["language"] = language
    return model.transcribe(str(audio_path), **kwargs)


def _check_free_space_gb(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1024 ** 3)


def _llm_feedback_fallback(
    transcript_text: str,
    content: ContentScores | None = None,
    target: str = "investor",
) -> dict[str, Any]:
    """
    Rule-based jury-aware feedback.
    Uses content analysis (substance scores) to generate targeted, specific feedback
    calibrated to the jury type (investor, yc, hec, station_f, vc_series_a, angel, corporate).
    """
    if content is None:
        content = _content_analysis(transcript_text)

    # Jury display names used in feedback text
    _JURY_NAMES: dict[str, str] = {
        "investor":    "Un investisseur seed",
        "yc":          "Un partner Y Combinator",
        "hec":         "Un jury HEC/ESCP",
        "station_f":   "Un évaluateur Station F",
        "vc_series_a": "Un investisseur Série A",
        "angel":       "Un business angel",
        "corporate":   "Un partenaire corporate",
    }
    jury_name = _JURY_NAMES.get(str(target or "investor").lower(), "Un investisseur")

    # ── Identify weakest dimensions ─────────────────────────────────────────
    dim_scores = {
        "problem": content.problem, "solution": content.solution,
        "market": content.market, "traction": content.traction,
        "business_model": content.business_model, "team": content.team,
        "ask": content.ask, "unique_insight": content.unique_insight,
    }
    weak_dims = sorted(dim_scores.items(), key=lambda x: x[1])[:4]  # 4 weakest
    strong_dims = [d for d, s in sorted(dim_scores.items(), key=lambda x: x[1], reverse=True) if s > 50]

    # ── Candidate feedback messages per dimension ───────────────────────────
    CRITICAL: dict[str, str] = {
        "problem": (
            f"Le problème client n'est pas formulé avec une douleur spécifique et chiffrée. "
            f"{jury_name} attend : qui souffre, combien ça coûte, pourquoi maintenant."
        ),
        "solution": (
            "La différenciation de la solution est insuffisante. Il faut expliquer en quoi vous êtes "
            "10x meilleur que l'alternative actuelle (Excel, concurrent, ou 'rien'). "
            "Évitez 'nous utilisons l'IA' sans expliquer le vrai avantage."
        ),
        "market": (
            "La taille de marché n'est pas quantifiée (TAM/SAM). "
            "Un chiffre précis (ex: 'marché de 12Mds €, croissant à 18% CAGR') est indispensable."
        ),
        "traction": (
            "Aucune métrique de traction claire (MRR, utilisateurs actifs, retention, croissance mensuelle). "
            f"{jury_name} rejette systématiquement les pitches sans preuve concrète d'adoption."
        ),
        "business_model": (
            "Le modèle de revenus n'est pas explicite. Qui paie, combien, à quelle fréquence ? "
            "Les métriques unitaires (CAC, LTV, marge brute) ne sont pas mentionnées."
        ),
        "team": (
            "L'expertise de l'équipe n'est pas clairement reliée au problème. "
            "Expliquez pourquoi vos expériences, votre accès terrain ou vos réussites passées vous donnent "
            "un avantage concret pour résoudre ce problème."
        ),
        "ask": (
            "La levée n'est pas assez précise : montant recherché, usage des fonds et jalons à 18 mois. "
            f"Sans ces éléments, {jury_name.lower()} ne peut pas évaluer l'efficacité du capital."
        ),
        "unique_insight": (
            "Aucun argument de timing clair n'apparaît. "
            "Expliquez pourquoi le moment est le bon maintenant : qu'est-ce que vous savez avant les autres, "
            "et quel changement récent rend cette solution possible ou nécessaire aujourd'hui ?"
        ),
    }

    # Jury-specific overrides for the dimensions they weight most
    _TARGET_CRITICAL_OVERRIDES: dict[str, dict[str, str]] = {
        "hec": {
            "team": (
                "Le jury HEC/ESCP attend une démonstration de leadership et de complémentarité. "
                "Expliquez comment chaque fondateur contribue à la vision long terme du projet."
            ),
            "unique_insight": (
                "La vision long terme et l'impact sociétal ne sont pas suffisamment articulés. "
                "Un jury Grandes Écoles évalue la profondeur de réflexion stratégique, pas seulement la traction."
            ),
        },
        "yc": {
            "traction": (
                "Un partner YC veut voir la croissance hebdomadaire brute, pas des statistiques globales. "
                "Donnez le chiffre WoW précis et expliquez ce qui l'a accéléré récemment."
            ),
            "problem": (
                "Pour YC, le problème doit être formulé en termes de PMF : qui est l'utilisateur, "
                "est-il désespéré de trouver une solution, et combien paierait-il aujourd'hui ?"
            ),
        },
        "station_f": {
            "market": (
                "Station F veut voir votre stratégie d'ancrage sur le marché français avant l'expansion. "
                "Précisez votre TAM France et votre plan de déploiement géographique."
            ),
            "traction": (
                "L'évaluateur Station F cherche des preuves d'adoption locale : "
                "combien d'utilisateurs ou clients actifs en France, et quelle est leur satisfaction (NPS) ?"
            ),
        },
        "vc_series_a": {
            "traction": (
                "Un investisseur Série A exige des métriques revenue solides : ARR, churn mensuel < 2%, "
                "et un rythme de croissance MoM documenté sur 6 mois minimum."
            ),
            "business_model": (
                "Le ratio LTV/CAC doit être ≥ 3x avec un payback period clair. "
                "Un investisseur Série A ne peut pas valider la thèse sans ces métriques unitaires."
            ),
        },
        "corporate": {
            "solution": (
                "Un partenaire corporate veut savoir comment votre solution s'intègre dans son SI existant. "
                "Précisez les APIs, les standards de sécurité, et le délai de déploiement."
            ),
            "ask": (
                "Pour un partenariat corporate, précisez le type de collaboration souhaitée : "
                "pilote POC, licence technologique, co-développement ou investissement stratégique."
            ),
        },
    }

    # Apply target-specific overrides
    overrides = _TARGET_CRITICAL_OVERRIDES.get(str(target or "investor").lower(), {})
    for dim, text in overrides.items():
        CRITICAL[dim] = text

    STRONG: dict[str, str] = {
        "problem": "Le problème client est bien articulé — la douleur est tangible.",
        "solution": "La solution paraît différenciée avec un avantage compétitif identifiable.",
        "market": "La taille de marché est mentionnée et quantifiée.",
        "traction": "Il y a des signaux de traction — métriques ou clients mentionnés.",
        "business_model": "Le modèle économique est clairement exprimé.",
        "team": "L'équipe présente des signaux de crédibilité et d'expertise.",
        "ask": "L'ask est formulé avec un montant spécifique.",
        "unique_insight": "Un insight unique ou avantage concurrentiel est articulé.",
    }
    ADVICE: dict[str, str] = {
        "problem": (
            "Reformule le problème en une phrase : "
            "'[Client type] perd [X€/heures] par [période] à cause de [problème spécifique].' "
            "Valide avec 3 citations client réelles."
        ),
        "solution": (
            "Ajoute une slide de comparaison direct vs top-3 alternatives: "
            "montre 3 dimensions clés où tu es 10x meilleur, avec données à l'appui."
        ),
        "market": (
            "Utilise la méthode top-down ET bottom-up: "
            "TAM global → SAM cible réaliste → SOM an 3 avec hypothèses chiffrées."
        ),
        "traction": (
            "Présente une courbe de croissance mensuelle sur 6 mois minimum. "
            "Concentre-toi sur une ou deux métriques nord-étoile plutôt que dix chiffres dispersés."
        ),
        "business_model": (
            "Articule en 30s: prix unitaire × volume cible × marge brute = revenus an 3. "
            "Puis montre le payback period CAC/LTV ≥ 3."
        ),
        "team": (
            "Pour chaque fondateur : un rôle clair, une réalisation quantifiée, "
            "et un lien direct avec le problème traité. Résume ensuite en une phrase pourquoi l'équipe est "
            "particulièrement bien placée pour gagner sur ce marché."
        ),
        "ask": (
            "Termine avec une phrase simple : 'Nous levons X millions pour atteindre tels jalons en 18 mois. "
            "Cela nous permettra d'atteindre telle métrique cible.'"
        ),
        "unique_insight": (
            "Ajoute une slide 'Why Now', autrement dit 'pourquoi maintenant ?' : quelle convergence de tendances "
            "rend cette solution beaucoup plus simple, rentable ou nécessaire qu'il y a 3 ans ?"
        ),
    }

    # Build critical points from 3 weakest dimensions
    critical_points = [CRITICAL[d] for d, _ in weak_dims[:3]]
    # Build advice from 2 most impactful improvements
    concrete_advice = [ADVICE[d] for d, _ in weak_dims[:2]]
    # Highlights from strong dimensions
    highlights = [STRONG[d] for d in strong_dims[:3]]
    # Next steps: remaining weak dimensions' advice
    next_steps = [ADVICE[d] for d, _ in weak_dims[2:4] if d in ADVICE]
    # Content score summary
    content_scores_dict = {d: s for d, s in dim_scores.items()}

    return _humanize_feedback_payload({
        "critical_points": critical_points[:3],
        "concrete_advice": concrete_advice[:2],
        "highlights": highlights[:3],
        "next_steps": next_steps[:2],
        "content_scores": content_scores_dict,
        "substance_score": content.substance_score,
        "engine": f"fallback_rule_based_{target or 'investor'}",
    })


def _humanize_feedback_text(text: str) -> str:
    if not text:
        return text
    normalized = text
    replacements = [
        (r"[Ll]['’]ask n['’]est pas précis", "La levée n'est pas assez précise"),
        (r"\bFounder-market fit\b", "adéquation fondateur-marché"),
        (r"\bfounder-market fit\b", "adéquation fondateur-marché"),
        (
            r"['\"]Why Now(?:\s*\(pourquoi maintenant\))?['\"](?:\s*\(pourquoi maintenant\))?",
            '"Why Now" (pourquoi maintenant)',
        ),
        (r"\bWhy Now\b(?!\s*\(pourquoi maintenant\))", "Why Now (pourquoi maintenant)"),
        (r"\bMoM\b", "mensuelle"),
        (r"\bnord étoiles\b", "nord-étoile"),
        (r"\b[Ll]['’]ask\b", "la levée"),
        (r"\bask\b", "levée demandée"),
        (r"\bdu runway\b", "de la trésorerie disponible"),
        (r"\brunway\b", "trésorerie disponible"),
        (r"\bYC\b", "Y Combinator"),
        (r"\b10x\b", "dix fois"),
        (
            r"L'expertise de l'équipe n'est pas reliée au problème\. Expliquez pourquoi VOUS êtes les mieux placés pour résoudre ce problème \(adéquation fondateur-marché\)\.",
            "L'expertise de l'équipe n'est pas clairement reliée au problème. Expliquez en quoi vos expériences et votre accès terrain vous donnent un avantage concret pour résoudre ce problème.",
        ),
        (
            r"Focus sur 1-2 métriques nord étoiles plutôt que 10 métriques disparates\.",
            "Concentre-toi sur une ou deux métriques nord-étoile plutôt que dix chiffres dispersés.",
        ),
    ]
    for pattern, repl in replacements:
        normalized = re.sub(pattern, repl, normalized)

    cleanup_rules = [
        (
            r'"Why Now(?:\s*\(pourquoi maintenant\))?"(?:\s*\(pourquoi maintenant\))?',
            '"Why Now" (pourquoi maintenant)',
        ),
        (r"Why Now \(pourquoi maintenant\) \(pourquoi maintenant\)", "Why Now (pourquoi maintenant)"),
    ]
    for pattern, repl in cleanup_rules:
        normalized = re.sub(pattern, repl, normalized)

    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _humanize_feedback_payload(payload: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(payload)
    for key in ("critical_points", "concrete_advice", "highlights", "next_steps"):
        values = cleaned.get(key)
        if isinstance(values, list):
            cleaned[key] = [_humanize_feedback_text(str(v)) for v in values]
    return cleaned


def _extract_last_valid_json(raw: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    last_obj: dict[str, Any] | None = None
    for idx, ch in enumerate(raw):
        if ch != "{":
            continue
        try:
            obj, _end = decoder.raw_decode(raw[idx:])
            if isinstance(obj, dict):
                last_obj = obj
        except Exception:
            continue
    return last_obj


def _ollama_generate_json(prompt: str, model: str, timeout_sec: int) -> dict[str, Any] | None:
    host = str(os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")).strip() or "127.0.0.1:11434"
    if not host.startswith("http://") and not host.startswith("https://"):
        host = f"http://{host}"
    url = host.rstrip("/") + "/api/generate"

    payload = {
        "model": model,
        "prompt": prompt,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.2},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = resp.read().decode("utf-8", errors="ignore")
            wrapper = json.loads(body)
            text = str(wrapper.get("response") or "").strip()
            if not text:
                return None
            obj = _extract_last_valid_json(text)
            if obj:
                return obj
    except Exception:
        return None

    return None


def _generate_structured_feedback(
    transcript_text: str,
    engine: str,
    ollama_model: str,
    llm_timeout_sec: int,
    content: ContentScores | None = None,
) -> dict[str, Any]:
    if not transcript_text.strip():
        return _llm_feedback_fallback(transcript_text, content)

    if content is None:
        content = _content_analysis(transcript_text)

    if engine == "ollama":
        # Build a structured YC-style prompt enriched with our content pre-analysis
        weak_dims = sorted(content.evidence.items(), key=lambda x: len(x[1]))[:4]
        weak_hint = ", ".join(d for d, _ in weak_dims if not _)
        prompt = (
            "You are a strict Y Combinator partner reviewing a pitch transcript.\n"
            "Your job: identify the 3 biggest weaknesses in SUBSTANCE (not delivery style).\n"
            f"Pre-analysis identified these weak areas: {weak_hint or 'none identified yet'}.\n"
            "Evaluate: problem specificity, solution differentiation, market size proof, "
            "traction evidence, business model clarity, team credibility, ask precision, unique insight.\n"
            "Return ONLY this JSON (no markdown):\n"
            '{"critical_points":["...","...","..."],"concrete_advice":["...","..."],'
            '"highlights":["..."],"next_steps":["...","..."]}\n'
            f"Transcript:\n{transcript_text[:12000]}"
        )
        try:
            payload = _ollama_generate_json(prompt, ollama_model, llm_timeout_sec)
            if payload is None:
                proc = subprocess.run(
                    [_resolve_ollama_cmd(), "run", ollama_model, "--format", "json", "--hidethinking", prompt],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="ignore",
                    timeout=llm_timeout_sec,
                )
                raw = (proc.stdout or "").strip()
                if proc.returncode == 0 and raw:
                    payload = _extract_last_valid_json(raw)

            if payload:
                crit = payload.get("critical_points", [])
                adv = payload.get("concrete_advice", [])
                if isinstance(crit, list) and isinstance(adv, list) and len(crit) >= 2:
                    return _humanize_feedback_payload({
                        "critical_points": [str(x) for x in crit[:3]],
                        "concrete_advice": [str(x) for x in adv[:2]],
                        "highlights": [str(x) for x in payload.get("highlights", [])[:3]],
                        "next_steps": [str(x) for x in payload.get("next_steps", [])[:2]],
                        "content_scores": {d: getattr(content, d) for d in YC_CONTENT_KEYWORDS},
                        "substance_score": content.substance_score,
                        "engine": f"ollama:{ollama_model}",
                    })
        except Exception:
            pass

    return _llm_feedback_fallback(transcript_text, content)


def _compute_visual_energy(video_path: Path, sample_points: int = 60) -> float:
    try:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return 50.0

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count <= 1:
            cap.release()
            return 50.0

        indices = [int(i) for i in torch.linspace(0, frame_count - 1, min(sample_points, frame_count)).tolist()]
        prev = None
        motion_values: list[float] = []

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev is not None:
                diff = cv2.absdiff(gray, prev)
                motion_values.append(float(diff.mean()))
            prev = gray

        cap.release()
        if not motion_values:
            return 50.0
        motion = sum(motion_values) / len(motion_values)
        return round(max(0.0, min(100.0, motion * 2.5)), 2)
    except Exception:
        return 50.0


def _analyze_nonverbal_signals(video_path: Path, sample_points: int = 72) -> dict[str, Any]:
    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError("video_unavailable")

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count <= 1:
            raise RuntimeError("invalid_video")

        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

        indices = [int(i) for i in torch.linspace(0, frame_count - 1, min(sample_points, frame_count)).tolist()]

        frames_seen = 0
        face_frames = 0
        eye_contact_frames = 0
        face_centers: list[tuple[float, float]] = []
        motion_values: list[float] = []
        gesture_values: list[float] = []
        prev_gray = None

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            frames_seen += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape[:2]

            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
            if len(faces) > 0:
                face_frames += 1
                x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                face_centers.append(((x + fw / 2.0) / max(1.0, float(w)), (y + fh / 2.0) / max(1.0, float(h))))
                roi_gray = gray[y:y + fh, x:x + fw]
                eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=6, minSize=(12, 12))
                if len(eyes) >= 2:
                    eye_contact_frames += 1

            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray)
                motion_values.append(float(diff.mean()))
                y1, y2 = int(h * 0.45), int(h * 0.95)
                x1, x2 = int(w * 0.2), int(w * 0.8)
                roi = diff[y1:y2, x1:x2]
                if roi.size > 0:
                    gesture_values.append(float(roi.mean()))

            prev_gray = gray

        cap.release()
        if frames_seen <= 0:
            raise RuntimeError("no_frames")

        face_presence = face_frames / float(frames_seen)
        eye_contact = (eye_contact_frames / float(face_frames)) if face_frames else 0.0

        if len(face_centers) >= 3:
            cx_vals = torch.tensor([p[0] for p in face_centers], dtype=torch.float32)
            cy_vals = torch.tensor([p[1] for p in face_centers], dtype=torch.float32)
            jitter = float(torch.std(cx_vals) + torch.std(cy_vals))
            posture_stability = max(0.0, min(100.0, 100.0 - jitter * 260.0))
        else:
            posture_stability = 55.0

        visual_energy = max(0.0, min(100.0, (sum(motion_values) / len(motion_values) * 2.5) if motion_values else 50.0))
        gesture_activity = max(0.0, min(100.0, (sum(gesture_values) / len(gesture_values) * 3.2) if gesture_values else 40.0))

        nonverbal_score = round(
            0.35 * (eye_contact * 100.0)
            + 0.30 * posture_stability
            + 0.20 * gesture_activity
            + 0.15 * (face_presence * 100.0),
            2,
        )

        return {
            "frames_analyzed": int(frames_seen),
            "face_presence": round(face_presence, 3),
            "eye_contact": round(eye_contact, 3),
            "posture_stability": round(posture_stability, 2),
            "gesture_activity": round(gesture_activity, 2),
            "visual_energy": round(visual_energy, 2),
            "nonverbal_score": nonverbal_score,
            "low_eye_contact": bool(eye_contact < 0.40),
            "unstable_posture": bool(posture_stability < 52.0),
            "low_gesture_activity": bool(gesture_activity < 24.0),
            "high_gesture_noise": bool(gesture_activity > 82.0),
        }
    except Exception:
        return {
            "frames_analyzed": 0,
            "face_presence": 0.0,
            "eye_contact": 0.0,
            "posture_stability": 50.0,
            "gesture_activity": 50.0,
            "visual_energy": 50.0,
            "nonverbal_score": 50.0,
            "low_eye_contact": False,
            "unstable_posture": False,
            "low_gesture_activity": False,
            "high_gesture_noise": False,
        }


def _compute_congruence(
    energy_audio: float,
    transcript_text: str,
    video_path: Path,
    nonverbal: dict[str, Any] | None = None,
) -> dict[str, Any]:
    text_lower = transcript_text.lower()
    enthusiastic_terms = ["excited", "amazing", "incredible", "huge", "great", "opportunity", "growth"]
    enthusiasm_text = min(100.0, 20.0 + 12.0 * sum(text_lower.count(t) for t in enthusiastic_terms))
    enthusiasm_audio = max(0.0, min(100.0, energy_audio))
    enthusiasm_video = float((nonverbal or {}).get("visual_energy", _compute_visual_energy(video_path)))
    nonverbal_score = float((nonverbal or {}).get("nonverbal_score", 50.0))

    spread = abs(enthusiasm_text - enthusiasm_audio) + abs(enthusiasm_text - enthusiasm_video)
    congruence = max(0.0, min(100.0, 100.0 - (spread / 2.0)))
    return {
        "text_enthusiasm": round(enthusiasm_text, 2),
        "audio_enthusiasm": round(enthusiasm_audio, 2),
        "video_enthusiasm": round(enthusiasm_video, 2),
        "nonverbal_score": round(nonverbal_score, 2),
        "congruence_score": round(congruence, 2),
    }


def _content_analysis(transcript_text: str, lang: str | None = None) -> ContentScores:
    """
    Evaluate 8 YC substance dimensions from transcript text.
    Returns ContentScores with per-dimension scores (0-100) and matched evidence.

    Supports English and French automatically — keywords from both languages are
    evaluated; a French transcript matches French keywords, English matches English ones.

    Based on YC evaluation criteria:
    - Problem: specific, painful, sizeable
    - Solution: differentiated, technically clear, 10x
    - Market: quantified TAM/SAM/SOM
    - Traction: real metrics (MRR, users, growth %)
    - Business model: revenue model + unit economics
    - Team: domain expertise + credibility signals
    - Ask: specific amount + use of funds + milestones
    - Unique insight / Why Now: unfair advantage + timing
    """
    text = transcript_text.lower()
    # Check if text has numbers (quantification bonus)
    has_numbers = bool(re.search(r'\b\d+[\.,]?\d*\s*(%|x|k|m|b|million|billion|thousand)?\b', text))
    # Check for percentage mentions
    has_percentages = bool(re.search(r'\b\d+\s*%', text))
    # Check for specific large numbers (market size, metrics)
    has_large_numbers = bool(re.search(r'\b\d{3,}[\.,]?\d*\s*(million|billion|thousand|milliard|k\b)', text))

    # Calibration constants per dimension (raw score → 0-100)
    # Higher = more generous scoring for that dimension (raw * scale capped at 100)
    DIM_SCALE: dict[str, float] = {
        "problem": 6.5, "solution": 7.0, "market": 6.0,
        "traction": 5.5, "business_model": 9.0, "team": 8.0,
        "ask": 10.0, "unique_insight": 11.0,
    }

    # Merge EN + FR keyword sets so both languages score correctly.
    # A French transcript only matches French keywords; English matches English ones.
    # The union is safe because real crossover is negligible.
    _merged_keywords: dict[str, dict[str, list[tuple[str, float]]]] = {}
    for dim in YC_CONTENT_KEYWORDS:
        groups = dict(YC_CONTENT_KEYWORDS[dim])
        for grp, kws in FR_YC_CONTENT_KEYWORDS.get(dim, {}).items():
            groups[f"fr_{grp}"] = list(kws)
        _merged_keywords[dim] = groups

    dim_scores: dict[str, float] = {}
    dim_evidence: dict[str, list[str]] = {}

    for dim, groups in _merged_keywords.items():
        raw = 0.0
        evidence: list[str] = []
        for group_name, keywords in groups.items():
            for kw, weight in keywords:
                if kw.lower() in text:
                    raw += weight
                    if kw not in evidence:
                        evidence.append(kw)

        # Dimension-specific boosts for concise English YC demos.
        if dim == "traction":
            if re.search(r"\b(saved over|over\s+\d[\d,\.]*\s+(users|sessions|customers)|\d[\d,\.]*\s+(users|customers|sessions))\b", text):
                raw += 3.0
                if "quantified traction" not in evidence:
                    evidence.append("quantified traction")
        elif dim == "solution":
            if re.search(r"\b(we (are )?building|helps\s+[a-z]|solves?\s+(this\s+)?problem|only thing\s+(we'?ve|we have)\s+tried)\b", text):
                raw += 2.5
                if "problem-solution clarity" not in evidence:
                    evidence.append("problem-solution clarity")
        elif dim == "team":
            if re.search(r"\b(software engineers?|founders?|co-?founders?|cto|ceo|data scientists?|researchers?)\b", text):
                raw += 2.0
                if "team background" not in evidence:
                    evidence.append("team background")
        elif dim == "unique_insight":
            if re.search(r"\b(competitive advantage|unfair advantage|we noticed|proprietary|defensible|network effect|data advantage|game.?changer|breakthrough|for the first time|nobody has|uniquely positioned|powered by ai|using ai|machine learning|llm|gpt)\b", text):
                raw += 3.0
                if "tech differentiation" not in evidence:
                    evidence.append("tech differentiation")
        elif dim == "ask":
            if re.search(r"\b(we.?re (looking|raising|seeking)|join us|partner with us|invest|funding|opportunity|scale up|grow our|this is why we.?re here|we.?d love to)\b", text):
                raw += 2.5
                if "call to action" not in evidence:
                    evidence.append("call to action")
        elif dim == "business_model":
            if re.search(r"\b(subscription|saas|pricing|per user|per month|charge|revenue|freemium|enterprise|pro plan|free trial|pay per|tier|upsell)\b", text):
                raw += 2.0
                if "monetization signal" not in evidence:
                    evidence.append("monetization signal")

        # Quantification bonus
        if has_large_numbers and evidence:
            raw *= 1.20
        elif has_numbers and evidence:
            raw *= 1.10
        if has_percentages and evidence and dim in ("traction", "market", "business_model"):
            raw *= 1.10
        score = round(min(100.0, raw * DIM_SCALE[dim]), 1)
        dim_scores[dim] = score
        dim_evidence[dim] = evidence[:6]  # cap to 6 hits for display

    scoring_mode = str(os.environ.get("CONTENT_SCORING_MODE", "hybrid")).strip().lower()
    embed_scores = _embedding_dimension_scores(transcript_text)
    if scoring_mode in {"hybrid", "embedding"} and embed_scores:
        if scoring_mode == "embedding":
            alpha = 0.0
        else:
            alpha = 0.65  # lexical weight
        for dim in dim_scores:
            lexical = float(dim_scores[dim])
            embed = float(embed_scores.get(dim, lexical))
            merged = alpha * lexical + (1.0 - alpha) * embed
            dim_scores[dim] = round(max(0.0, min(100.0, merged)), 1)
            if scoring_mode == "embedding":
                dim_evidence[dim] = ["embedding_semantic_match"]
            else:
                if "embedding_semantic_match" not in dim_evidence[dim]:
                    dim_evidence[dim].append("embedding_semantic_match")

    # Weighted substance score (YC weights more traction, solution, problem)
    weights = {
        "problem": 0.18, "solution": 0.15, "market": 0.12,
        "traction": 0.20, "business_model": 0.10, "team": 0.10,
        "ask": 0.08, "unique_insight": 0.07,
    }
    active_dims = _load_active_dimensions_runtime()
    if active_dims:
        weights = {k: v for k, v in weights.items() if k in active_dims}
        norm = sum(weights.values())
        if norm > 0:
            weights = {k: (v / norm) for k, v in weights.items()}
    substance = round(sum(dim_scores[d] * w for d, w in weights.items()), 1)

    return ContentScores(
        problem=dim_scores["problem"],
        solution=dim_scores["solution"],
        market=dim_scores["market"],
        traction=dim_scores["traction"],
        business_model=dim_scores["business_model"],
        team=dim_scores["team"],
        ask=dim_scores["ask"],
        unique_insight=dim_scores["unique_insight"],
        substance_score=substance,
        evidence=dim_evidence,
    )


def _compute_accelerator_judgment(
    content: ContentScores,
    scores: AutoScores,
    qr: QualityReport,
    congruence: dict[str, Any],
    nonverbal: dict[str, Any] | None = None,
) -> dict[str, Any]:
    dim_scores = {
        "problem": content.problem,
        "solution": content.solution,
        "market": content.market,
        "traction": content.traction,
        "business_model": content.business_model,
        "team": content.team,
        "ask": content.ask,
        "unique_insight": content.unique_insight,
    }

    framework_scores: dict[str, float] = {}
    runtime_yc_weights = _load_calibrated_yc_weights_runtime()
    for framework, weights in ACCELERATOR_RUBRIC_WEIGHTS.items():
        applied_weights = runtime_yc_weights if framework == "yc" and runtime_yc_weights else weights
        score = sum(float(dim_scores.get(dim, 0.0)) * float(w) for dim, w in applied_weights.items())
        framework_scores[framework] = round(score, 1)

    delivery_score = round(
        0.35 * float(scores.clarity)
        + 0.25 * float(scores.structure)
        + 0.20 * float(scores.speech_rate)
        + 0.20 * float(scores.energy),
        1,
    )
    execution_readiness = round(
        0.45 * framework_scores.get("techstars", 0.0)
        + 0.25 * framework_scores.get("500_global", 0.0)
        + 0.30 * delivery_score,
        1,
    )
    investability = round(
        0.50 * framework_scores.get("yc", 0.0)
        + 0.20 * framework_scores.get("seedcamp", 0.0)
        + 0.20 * float(congruence.get("congruence_score", 50.0))
        + 0.06 * delivery_score
        + 0.04 * float((nonverbal or {}).get("nonverbal_score", 50.0)),
        1,
    )

    weak_dimensions = sorted(dim_scores.items(), key=lambda x: x[1])[:4]
    quality_flags = {
        "too_fast": bool(qr.wpm > 185),
        "too_slow": bool(qr.wpm < 110),
        "low_congruence": bool(float(congruence.get("congruence_score", 100.0)) < 45.0),
        "low_clarity": bool(float(scores.clarity) < 65.0),
        "low_eye_contact": bool((nonverbal or {}).get("low_eye_contact", False)),
        "unstable_posture": bool((nonverbal or {}).get("unstable_posture", False)),
        "noisy_gesture": bool((nonverbal or {}).get("high_gesture_noise", False)),
    }

    return {
        "framework_scores": framework_scores,
        "delivery_score": delivery_score,
        "execution_readiness": execution_readiness,
        "investability_score": investability,
        "weak_dimensions": [{"dimension": d, "score": round(v, 1)} for d, v in weak_dimensions],
        "quality_flags": quality_flags,
    }


def _derive_prosody_profile(
    scores: AutoScores,
    qr: QualityReport,
    congruence: dict[str, Any],
) -> dict[str, Any]:
    wpm = float(qr.wpm or 0.0)
    energy = float(scores.energy or 0.0)
    congruence_score = float(congruence.get("congruence_score", 50.0) or 50.0)

    if wpm > 178:
        rhythm_state = "fast"
        rhythm_feedback = (
            "Rythme trop rapide: marque une micro-pause entre chaque idée clé et ralentis sur les chiffres."
        )
        sapi_rate_delta = -2
        pyttsx3_rate_delta = -16
        ssml_rate_pct = 92
        pause_ms = 280
        pause_style = "strong"
    elif wpm < 108:
        rhythm_state = "slow"
        rhythm_feedback = (
            "Rythme trop lent: enchaîne les phrases de preuve plus vite et garde des transitions courtes."
        )
        sapi_rate_delta = 2
        pyttsx3_rate_delta = 14
        ssml_rate_pct = 106
        pause_ms = 170
        pause_style = "light"
    else:
        rhythm_state = "balanced"
        rhythm_feedback = (
            "Rythme globalement correct: garde des pauses courtes et régulières avant les points stratégiques."
        )
        sapi_rate_delta = 0
        pyttsx3_rate_delta = 0
        ssml_rate_pct = 98
        pause_ms = 200
        pause_style = "balanced"

    if energy < 36 or congruence_score < 45:
        intonation_state = "flat"
        intonation_feedback = (
            "Intonation trop plate: monte la voix sur la valeur client et sur la vision long terme."
        )
        ssml_pitch = "+1st"
    elif energy > 78 and wpm > 170:
        intonation_state = "overdriven"
        intonation_feedback = (
            "Intonation trop tendue: baisse légèrement l'intensité sur les transitions et garde un ton posé."
        )
        ssml_pitch = "-0.5st"
    else:
        intonation_state = "balanced"
        intonation_feedback = (
            "Intonation convaincante: accentue uniquement les mots de preuve et de différenciation."
        )
        ssml_pitch = "+0.4st"

    return {
        "rhythm_state": rhythm_state,
        "intonation_state": intonation_state,
        "rhythm_feedback": rhythm_feedback,
        "intonation_feedback": intonation_feedback,
        "sapi_rate_delta": sapi_rate_delta,
        "pyttsx3_rate_delta": pyttsx3_rate_delta,
        "ssml_rate_pct": ssml_rate_pct,
        "ssml_pitch": ssml_pitch,
        "pause_ms": pause_ms,
        "pause_style": pause_style,
        "source_wpm": round(wpm, 1),
        "source_energy": round(energy, 2),
        "source_congruence": round(congruence_score, 2),
    }


def _build_feedback_script(
    feedback: dict[str, Any],
    congruence: dict[str, Any],
    prosody_profile: dict[str, Any] | None = None,
    nonverbal_profile: dict[str, Any] | None = None,
    readiness_gate: dict[str, Any] | None = None,
) -> str:
    cp = feedback.get("critical_points", ["Point critique indisponible."] * 3)
    adv = feedback.get("concrete_advice", ["Conseil indisponible."] * 2)
    highlights = feedback.get("highlights", [])
    substance = feedback.get("substance_score")
    content_scores = feedback.get("content_scores", {})

    # Identify 2 weakest substance dimensions for mention in script
    weak = sorted(content_scores.items(), key=lambda x: x[1])[:2] if content_scores else []
    weak_labels = {"problem": "clarté du problème", "solution": "différenciation",
                   "market": "dimensionnement du marché", "traction": "traction chiffrée",
                   "business_model": "modèle économique", "team": "crédibilité de l'équipe",
                   "ask": "précision de la levée", "unique_insight": "timing et insight différenciant"}
    weak_mentions = " et ".join(weak_labels.get(d, d) for d, _ in weak) if weak else None

    parts = ["Bonjour. Voici mon retour sur ce pitch."]

    exceptional_signals = [
        "exceptionnel", "impressionnant", "remarquable", "excellent", "outstanding", "brillant",
        "élite", "rare", "très fort", "très solide",
    ]

    def _soft_positive(text: str) -> str:
        return f"Point positif: {text}"

    def _firm_missing(text: str) -> str:
        return f"Point manquant à corriger sans délai: {text}"

    def _surprised_exceptional(text: str) -> str:
        return f"Franchement, c'est remarquable: {text}"

    if highlights:
        hi0 = str(highlights[0])
        if any(sig in hi0.lower() for sig in exceptional_signals):
            parts.append(_surprised_exceptional(hi0))
        else:
            parts.append(_soft_positive(hi0))

    cp3 = cp[2] if len(cp) > 2 else "La clarté globale du message reste à renforcer."
    adv2 = adv[1] if len(adv) > 1 else "Appuie-toi sur des preuves sociales et des métriques concrètes."
    parts += [
        _firm_missing(f"D'abord, {cp[0]}"),
        _firm_missing(f"Ensuite, {cp[1]}"),
        _firm_missing(f"Et enfin, {cp3}"),
        f"Pour progresser: {adv[0]}",
        f"Et aussi: {adv2}",
    ]

    if weak_mentions:
        parts.append(f"Sur le fond, les points les plus fragiles sont {weak_mentions}.")

    if substance is not None:
        parts.append(f"Ton score de fond est de {round(substance)} sur cent.")

    congruence_score = congruence.get("congruence_score", 0)
    if congruence_score > 0:
        parts.append(f"La cohérence entre ta forme et ton fond atteint {round(congruence_score)} sur cent.")

    if prosody_profile:
        rhythm_feedback = prosody_profile.get("rhythm_feedback")
        intonation_feedback = prosody_profile.get("intonation_feedback")
        if rhythm_feedback:
            parts.append(f"Sur le rythme, {rhythm_feedback}")
        if intonation_feedback:
            parts.append(f"Pour l'intonation, {intonation_feedback}")

    if nonverbal_profile:
        if bool(nonverbal_profile.get("low_eye_contact")):
            parts.append("Augmente ton contact visuel caméra, tiens le regard deux à trois secondes par idée clé.")
        if bool(nonverbal_profile.get("unstable_posture")):
            parts.append("Stabilise l'axe tête-épaules et évite les mouvements parasites sur les messages importants.")
        if bool(nonverbal_profile.get("low_gesture_activity")):
            parts.append("Ajoute une gestuelle d'ouverture mesurée pour rythmer les transitions et renforcer les preuves.")
        if bool(nonverbal_profile.get("high_gesture_noise")):
            parts.append("Réduis les gestes répétitifs rapides et garde des gestes nets et intentionnels.")

    if readiness_gate:
        if readiness_gate.get("pass_next_stage"):
            parts.append("Ma décision: tu es prêt pour l'étape suivante.")
        else:
            parts.append("Ma décision est ferme: corrige d'abord les points bloquants avant de passer à la suite.")
        blockers = readiness_gate.get("blockers") or []
        if blockers:
            parts.append("Les informations manquantes ou insuffisantes sont: " + ", ".join(str(b) for b in blockers[:4]) + ".")

    return _humanize_feedback_text("\n".join(parts))


def _clean_encoding(text: str) -> str:
    """Fix encoding glitches: UTF-8 BOM, double-encoding, special chars."""
    if not text:
        return text

    cleaned = text

    # First try automatic double-encoding recovery (latin-1 bytes re-decoded as utf-8)
    try:
        recovered = cleaned.encode("latin-1").decode("utf-8")
        # Only accept if it actually made the text cleaner (fewer replacement chars)
        if recovered.count('\ufffd') < cleaned.count('\ufffd') or (
            'Ã' not in recovered and 'Ã' in cleaned
        ):
            cleaned = recovered
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass

    # Manual fallback table for any residual mojibake patterns
    replacements = {
        'Ã©': 'é', 'Ã¨': 'è', 'Ãª': 'ê', 'Ã«': 'ë',
        'Ã®': 'î', 'Ã¯': 'ï', 'Ã ': 'à', 'Ã¢': 'â',
        'Ã£': 'ã', 'Ã§': 'ç', 'Ã¹': 'ù', 'Ã»': 'û',
        'Ã¼': 'ü', 'Ã´': 'ô', 'Ã³': 'ó', 'Ã²': 'ò',
        'Ã±': 'ñ', 'Ã°': 'ð', 'Ã': 'À', 'Â ': 'à',
        'Â«': '«', 'Â»': '»', 'Â ': '\u00a0',
        'â€"': '–', 'â€"': '—', 'â€™': '\u2019',
        'â€œ': '\u201c', 'â€\x9d': '\u201d', 'â€': '"',
        'â‚¬': '€', 'â€¢': '•', 'â€¦': '…',
        'â‰¥': '≥', 'Ã—': '×',
    }
    for bad, good in replacements.items():
        cleaned = cleaned.replace(bad, good)

    cleaned = cleaned.replace('\ufeff', '')
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned


def _strip_urls_for_tts(text: str) -> str:
    """Remove raw URLs/domains so TTS never reads noisy links aloud."""
    if not text:
        return text

    cleaned = text
    cleaned = re.sub(r"\[([^\]]+)\]\((?:https?://|www\.)[^)]+\)", r"\1", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(?:https?://|www\.)\S+", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"\b[a-z0-9][a-z0-9.-]*\.(?:com|fr|io|ai|org|net|co|app|dev|tv|ly|me|gg|fm|be)\b(?:/\S*)?",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t\n\r,;:.-")
    return cleaned

def _build_readiness_gate(
    content: ContentScores,
    scores: AutoScores,
    congruence: dict[str, Any],
    accelerator_judgment: dict[str, Any],
    nonverbal: dict[str, Any],
) -> dict[str, Any]:
    blockers: list[str] = []

    if float(content.substance_score) < 58.0:
        blockers.append("fond YC insuffisant (<58)")
    if float(scores.clarity) < 60.0:
        blockers.append("clarté trop faible (<60)")
    if float(scores.structure) < 55.0:
        blockers.append("structure narrative trop faible (<55)")
    if float(congruence.get("congruence_score", 0.0)) < 55.0:
        blockers.append("congruence forme-fond trop faible (<55)")

    if bool(nonverbal.get("low_eye_contact")):
        blockers.append("contact visuel insuffisant")
    if bool(nonverbal.get("unstable_posture")):
        blockers.append("posture instable")

    investability = float(accelerator_judgment.get("investability_score", 0.0))
    if investability < 56.0:
        blockers.append("investability score trop faible (<56)")

    pass_next_stage = len(blockers) == 0
    confidence = round(
        0.4 * float(content.substance_score)
        + 0.2 * float(scores.clarity)
        + 0.15 * float(scores.structure)
        + 0.15 * float(congruence.get("congruence_score", 0.0))
        + 0.1 * float(nonverbal.get("nonverbal_score", 50.0)),
        1,
    )
    confidence = max(0.0, min(100.0, confidence))

    return {
        "pass_next_stage": pass_next_stage,
        "confidence": confidence,
        "blockers": blockers,
        "summary": "analysis_conclusive" if pass_next_stage else "analysis_not_conclusive",
    }


def _prepare_tts_text(text: str, prosody_profile: dict[str, Any] | None = None) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    replacements = {
        "©": " ",
        "®": " ",
        "™": " ",
        "•": ", ",
        "→": " puis ",
        "&": " et ",
        "�": " ",
    }
    for old, new in replacements.items():
        normalized = normalized.replace(old, new)
    speech_replacements = {
        "Why Now": "Why Now, pourquoi maintenant",
        "founder-market fit": "founder-market fit",
        "Founder-market fit": "Founder-market fit",
        "runway": "runway",
        "MoM": "mois sur mois",
        "L'ask": "La levée",
        "l'ask": "la levée",
        "YC": "Y Combinator",
    }
    for old, new in speech_replacements.items():
        normalized = normalized.replace(old, new)

    normalized = _strip_urls_for_tts(normalized)

    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")

    lines: list[str] = []
    for raw_line in normalized.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        line = re.sub(r"\s*[:;]\s*", ". ", line)
        line = re.sub(r"\s+", " ", line).strip()
        line = re.sub(r"([.!?])(?=[^\s])", r"\1 ", line)
        lines.append(line)

    normalized = "\n".join(lines).strip()
    pause_style = str((prosody_profile or {}).get("pause_style", "")).lower()
    if pause_style == "strong":
        normalized = normalized.replace(". ", ".\n")
    elif pause_style == "light":
        normalized = normalized.replace("\n", " ")
    return normalized


def _inject_ssml_language_tags(safe_text: str) -> str:
    tagged = safe_text
    tag_rules = [
        (r"\bY Combinator\b", '<lang xml:lang="en-US">Y Combinator</lang>'),
        (r"\bWhy Now\b", '<lang xml:lang="en-US">Why Now</lang>'),
        (r"\bfounder-market fit\b", '<lang xml:lang="en-US">founder-market fit</lang>'),
        (r"\bFounder-market fit\b", '<lang xml:lang="en-US">Founder-market fit</lang>'),
        (r"\bdemo day\b", '<lang xml:lang="en-US">demo day</lang>'),
        (r"\bpitch\b", '<lang xml:lang="en-US">pitch</lang>'),
        (r"\brunway\b", '<lang xml:lang="en-US">runway</lang>'),
    ]
    for pattern, repl in tag_rules:
        tagged = re.sub(pattern, repl, tagged)
    return tagged


def _build_ssml_text(text: str, prosody_profile: dict[str, Any] | None = None) -> str:
    profile = prosody_profile or {}
    rate_pct = int(profile.get("ssml_rate_pct", 100))
    pitch = str(profile.get("ssml_pitch", "+0st"))
    pause_ms = int(profile.get("pause_ms", 220))
    safe_text = _inject_ssml_language_tags(xml_escape(text))
    chunks = [c.strip() for c in re.split(r"(?<=[.!?])\s+", safe_text) if c.strip()]
    if not chunks:
        chunks = [safe_text]

    def _pitch_val(idx: int) -> str:
        if pitch.endswith("st"):
            try:
                base = float(pitch.replace("st", ""))
                contour = [0.2, -0.1, 0.0, 0.25, -0.15]
                delta = contour[idx % len(contour)]
                return f"{base + delta:+.1f}st"
            except Exception:
                return pitch
        return pitch

    body_parts: list[str] = []
    for idx, chunk in enumerate(chunks):
        words = max(1, len(re.findall(r"\w+", chunk)))
        end_mark = chunk[-1] if chunk else "."
        speed_adj = 1 if words <= 8 else -1 if words >= 20 else 0
        punctuation_adj = -1 if end_mark in ("?", "!") else 0
        chunk_rate = max(88, min(110, rate_pct + speed_adj + punctuation_adj))
        chunk_pitch = _pitch_val(idx)
        break_ms = pause_ms
        if end_mark in ("?", "!"):
            break_ms = int(min(380, pause_ms + 90))
        elif end_mark == ",":
            break_ms = int(max(120, pause_ms - 60))
        body_parts.append(
            f"<s><prosody rate=\"{chunk_rate}%\" pitch=\"{chunk_pitch}\">{chunk}</prosody>"
            f"<break time=\"{break_ms}ms\"/></s>"
        )
    body = " ".join(body_parts)
    return (
        "<speak version=\"1.0\" xml:lang=\"fr-FR\">"
        f"{body}"
        "</speak>"
    )


def _split_text_for_neural_tts(text: str, max_chars: int = 260) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", normalized) if s.strip()]
    if not sentences:
        return [normalized]

    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        candidate = sentence if not current else f"{current} {sentence}"
        if current and len(candidate) > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = candidate

    if current:
        chunks.append(current)
    return chunks


def _concat_wav_segments(segment_paths: list[Path], out_wav: Path, silence_ms: int = 180) -> bool:
    if not segment_paths:
        return False

    import wave

    params: tuple[int, int, int, str, str] | None = None
    merged = bytearray()

    for idx, segment_path in enumerate(segment_paths):
        if not segment_path.exists() or segment_path.stat().st_size <= 4096:
            return False
        with wave.open(str(segment_path), "rb") as wav_file:
            current_params = (
                wav_file.getnchannels(),
                wav_file.getsampwidth(),
                wav_file.getframerate(),
                wav_file.getcomptype(),
                wav_file.getcompname(),
            )
            if params is None:
                params = current_params
            elif current_params != params:
                return False
            merged.extend(wav_file.readframes(wav_file.getnframes()))

        if idx < len(segment_paths) - 1 and params is not None:
            num_channels, sample_width, frame_rate, _, _ = params
            silence_frames = int(frame_rate * silence_ms / 1000)
            merged.extend(b"\x00" * silence_frames * num_channels * sample_width)

    if params is None:
        return False

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wav_file:
        wav_file.setnchannels(params[0])
        wav_file.setsampwidth(params[1])
        wav_file.setframerate(params[2])
        wav_file.setcomptype(params[3], params[4])
        wav_file.writeframes(bytes(merged))
    return out_wav.exists() and out_wav.stat().st_size > 4096


def _concat_wav_segments_ffmpeg(segment_paths: list[Path], out_wav: Path, sample_rate: int) -> bool:
    if not segment_paths:
        return False
    ffmpeg_cmd = shutil.which("ffmpeg")
    if not ffmpeg_cmd:
        return False

    list_path = out_wav.with_suffix(".coqui_concat.txt")
    merged_tmp = out_wav.with_suffix(".coqui_merged.wav")
    try:
        list_content = "\n".join(f"file '{str(path).replace("'", "''")}'" for path in segment_paths)
        list_path.write_text(list_content + "\n", encoding="utf-8")

        concat_proc = subprocess.run(
            [
                ffmpeg_cmd,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_path),
                "-c",
                "copy",
                str(merged_tmp),
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if concat_proc.returncode != 0 or not merged_tmp.exists() or merged_tmp.stat().st_size <= 4096:
            return False

        if not _convert_to_wav(merged_tmp, out_wav, sample_rate):
            return False
        return out_wav.exists() and out_wav.stat().st_size > 4096
    except Exception:
        return False
    finally:
        try:
            list_path.unlink(missing_ok=True)
            merged_tmp.unlink(missing_ok=True)
        except Exception:
            pass


def _load_voice_profile(profile_path: Path) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "sapi_rate": 0,
        "pyttsx3_rate": 170,
        "target_wpm": TARGET_TTS_WPM,
        "runs": 0,
    }
    try:
        if profile_path.exists():
            loaded = json.loads(profile_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return {**defaults, **loaded}
    except Exception:
        pass
    return defaults


def _save_voice_profile(profile_path: Path, profile: dict[str, Any]) -> None:
    try:
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        profile_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def _estimate_wpm_from_wav(text: str, wav_path: Path) -> float | None:
    try:
        import wave
        words = max(1, len(re.findall(r"\b\w+\b", text)))
        with wave.open(str(wav_path), "rb") as wav_file:
            frames = wav_file.getnframes()
            rate = max(1, wav_file.getframerate())
            duration_sec = frames / rate
        if duration_sec <= 0:
            return None
        return float(words) / (duration_sec / 60.0)
    except Exception:
        return None


def _adapt_voice_profile(profile: dict[str, Any], observed_wpm: float | None) -> dict[str, Any]:
    if observed_wpm is None:
        profile["runs"] = int(profile.get("runs", 0)) + 1
        return profile

    target = float(profile.get("target_wpm", TARGET_TTS_WPM))
    error = target - observed_wpm

    sapi_rate = int(profile.get("sapi_rate", 0))
    py_rate = int(profile.get("pyttsx3_rate", 170))

    if error > 8:
        sapi_rate = min(6, sapi_rate + 1)
        py_rate = min(220, py_rate + 5)
    elif error < -8:
        sapi_rate = max(-6, sapi_rate - 1)
        py_rate = max(120, py_rate - 5)

    profile["sapi_rate"] = sapi_rate
    profile["pyttsx3_rate"] = py_rate
    profile["last_observed_wpm"] = round(observed_wpm, 2)
    profile["runs"] = int(profile.get("runs", 0)) + 1
    return profile


# ---------------------------------------------------------------------------
# Coach audio quality analysis — mirrors pitch _auto_scores for TTS output
# ---------------------------------------------------------------------------

# Path to the persistent quality log (one JSONL line per processed sample)
COACH_QUALITY_LOG_PATH = Path("data/assets/coach_audio_quality_log.jsonl")


def _analyze_coach_audio(
    text: str,
    wav_path: Path,
    target_prosody: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyse l'audio TTS du coach : WPM, énergie RMS, ratio silence, ZCR,
    variation d'énergie (energy_cv). Retourne un score composite [0-100] et
    des deltas vs le profil prosodique cible.

    Utilise torch pour les calculs vectorisés (même pattern que _compute_audio_energy).
    """
    import wave as _wave

    result: dict[str, Any] = {
        "wpm": None,
        "rms_energy": None,
        "energy_cv": None,
        "silence_ratio": None,
        "zcr": None,
        "composite_score": 50.0,
        "rate_delta": 0.0,
        "energy_delta": 0.0,
        "recommendations": [],
    }

    try:
        with _wave.open(str(wav_path), "rb") as wf:
            n_channels = wf.getnchannels()
            framerate = max(1, wf.getframerate())
            n_frames = wf.getnframes()
            sampwidth = wf.getsampwidth()
            raw_frames = wf.readframes(n_frames)

        duration_sec = n_frames / framerate
        if duration_sec <= 0 or not raw_frames or sampwidth != 2:
            return result

        # --- Decode PCM16 → float32 tensor (torch, same as _compute_audio_energy) ---
        waveform = torch.frombuffer(bytearray(raw_frames), dtype=torch.int16).float()
        if n_channels > 1:
            waveform = waveform.view(-1, n_channels).mean(dim=1)
        waveform = waveform / 32768.0  # normalize to [-1, 1]
        total = len(waveform)
        if total == 0:
            return result

        # --- WPM ---
        words = max(1, len(re.findall(r"\b\w+\b", text)))
        wpm = float(words) / (duration_sec / 60.0)
        result["wpm"] = round(wpm, 2)

        # --- RMS energy → [0, 100] (identical mapping to _compute_audio_energy) ---
        rms = float(torch.sqrt(torch.mean(waveform ** 2)))
        rms_score = min(100.0, max(0.0, rms * 600.0))
        result["rms_energy"] = round(rms_score, 2)

        # --- Energy CV: std/mean over 100ms windows (0=monotone, >0.5=expressive) ---
        window_size = max(1, framerate // 10)  # 100 ms
        n_windows = total // window_size
        if n_windows > 1:
            chunks = waveform[: n_windows * window_size].view(n_windows, window_size)
            w_rms = torch.sqrt(torch.mean(chunks ** 2, dim=1))
            cv = float(w_rms.std() / (w_rms.mean() + 1e-9))
        else:
            cv = 0.5
        result["energy_cv"] = round(cv, 4)

        # --- Silence ratio (frames with abs amplitude < 2% → pauses / silences) ---
        silence_ratio = float((torch.abs(waveform) < 0.02).float().mean())
        result["silence_ratio"] = round(silence_ratio, 4)

        # --- ZCR: zero crossing rate × 1000 (articulatory clarity proxy) ---
        sign_changes = (torch.sign(waveform[1:]) != torch.sign(waveform[:-1])).float()
        zcr = float(sign_changes.mean()) * 1000.0
        result["zcr"] = round(zcr, 2)

        # --- Composite score [0-100] ---
        # WPM score: optimal band 120-155 wpm for coach delivery
        if 120 <= wpm <= 155:
            wpm_score = 100.0
        elif wpm < 120:
            wpm_score = max(30.0, 100.0 - (120 - wpm) * 1.4)
        else:
            wpm_score = max(30.0, 100.0 - (wpm - 155) * 1.2)

        # Consistency: energy_cv ~0.20-0.50 is natural speech variation
        if 0.20 <= cv <= 0.50:
            consistency_score = 100.0
        elif cv < 0.20:
            consistency_score = max(40.0, 100.0 - (0.20 - cv) * 500.0)
        else:
            consistency_score = max(40.0, 100.0 - (cv - 0.50) * 300.0)

        # Pause score: 15-38% silence is natural (breathing + emphasis)
        sr = silence_ratio
        if 0.15 <= sr <= 0.38:
            pause_score = 100.0
        elif sr < 0.15:
            pause_score = max(40.0, 100.0 - (0.15 - sr) * 500.0)
        else:
            pause_score = max(40.0, 100.0 - (sr - 0.38) * 350.0)

        composite = round(
            0.30 * wpm_score
            + 0.25 * rms_score
            + 0.20 * consistency_score
            + 0.25 * pause_score,
            2,
        )
        result["composite_score"] = composite

        # --- Delta vs target prosody ---
        target = target_prosody or {}
        target_wpm = float(target.get("source_wpm", TARGET_TTS_WPM))
        target_energy = float(target.get("source_energy", 55.0))
        result["rate_delta"] = round(wpm - target_wpm, 2)
        result["energy_delta"] = round(rms_score - target_energy, 2)

        # --- Actionable recommendations ---
        recs: list[str] = []
        if wpm > 162:
            recs.append(f"Ralentir: {wpm:.0f} mots/min (cible ≤155). Réduire ssml_rate_pct ou faire une pause.")
        elif wpm < 108:
            recs.append(f"Accélérer: {wpm:.0f} mots/min (cible ≥115). Augmenter ssml_rate_pct.")
        if rms_score < 22:
            recs.append("Énergie trop faible — voix peu projetée. Revoir amplitude TTS ou normalisation FFmpeg.")
        elif rms_score > 88:
            recs.append("Énergie trop forte — risque de saturation.")
        if cv < 0.12:
            recs.append("Intonation monotone: energy_cv trop bas — variation d'intensité insuffisante.")
        if sr > 0.44:
            recs.append(f"Trop de silence: {sr:.0%} — vérifier artefacts TTS ou pauses SSML excessives.")
        elif sr < 0.08:
            recs.append("Débit trop continu: ajouter des <break> SSML entre les idées clés.")
        result["recommendations"] = recs

    except Exception as exc:
        result["error"] = str(exc)

    return result


def _update_voice_profile_from_coach_analysis(
    profile: dict[str, Any],
    coach_quality: dict[str, Any],
    target_prosody: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Mise à jour adaptative de voice_profile.json depuis les métriques du coach audio.

    Ajuste sapi_rate / pyttsx3_rate selon le WPM observé et met à jour ssml_rate_pct
    dans target_prosody si fourni (feedback direct sur le prochain appel TTS).
    """
    wpm = coach_quality.get("wpm")
    composite = float(coach_quality.get("composite_score", 50.0))

    # WPM-based rate adaptation (mirrors _adapt_voice_profile)
    if wpm is not None:
        target_wpm = float(profile.get("target_wpm", TARGET_TTS_WPM))
        error = target_wpm - float(wpm)
        sapi_rate = int(profile.get("sapi_rate", 0))
        py_rate = int(profile.get("pyttsx3_rate", 170))

        if error > 12:          # coach too slow → speed up
            sapi_rate = min(6, sapi_rate + 1)
            py_rate = min(220, py_rate + 5)
        elif error < -12:       # coach too fast → slow down
            sapi_rate = max(-6, sapi_rate - 1)
            py_rate = max(120, py_rate - 5)

        profile["sapi_rate"] = sapi_rate
        profile["pyttsx3_rate"] = py_rate
        profile["last_coach_wpm"] = round(float(wpm), 2)

    # SSML rate feedback: adjust ssml_rate_pct in target_prosody for next TTS call
    if target_prosody is not None:
        current_pct = int(target_prosody.get("ssml_rate_pct", 98))
        rate_delta = float(coach_quality.get("rate_delta", 0.0))
        if rate_delta > 15:     # too fast → decrease SSML rate
            target_prosody["ssml_rate_pct"] = max(88, current_pct - 2)
        elif rate_delta < -15:  # too slow → increase SSML rate
            target_prosody["ssml_rate_pct"] = min(112, current_pct + 2)

    profile["last_composite_score"] = round(composite, 2)
    profile["coach_analysis_runs"] = int(profile.get("coach_analysis_runs", 0)) + 1
    return profile


def _append_coach_quality_log(
    log_path: Path,
    sample_id: str,
    coach_quality: dict[str, Any],
    tts_engine: str,
) -> None:
    """Ajoute une ligne JSONL au journal de qualité du coach (signal d'entraînement futur)."""
    import datetime as _dt

    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        entry: dict[str, Any] = {
            "ts": _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "sample_id": sample_id,
            "tts_engine": tts_engine,
            **coach_quality,
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _select_edge_voice(tts_locale: str | None, tts_gender: str | None) -> str:
    locale = str(tts_locale or "fr-FR").lower()
    gender = str(tts_gender or "female").lower()

    if locale.startswith("fr"):
        # VivienneMultilingual: newer model, handles French+English terms natively
        return "fr-FR-VivienneMultilingualNeural" if gender != "male" else "fr-FR-RemyMultilingualNeural"
    if locale.startswith("en-gb"):
        return "en-GB-SoniaNeural" if gender != "male" else "en-GB-RyanNeural"
    return "en-US-JennyNeural" if gender != "male" else "en-US-GuyNeural"


def _build_edge_ssml(text: str, voice: str, prosody_profile: dict[str, Any] | None = None) -> str:
    """Wrap plain text in SSML with natural paragraph breaks for edge_tts."""
    profile = prosody_profile or {}
    locale = "fr-FR" if voice.startswith("fr") else "en-US"
    rate_pct = int(profile.get("ssml_rate_pct", 100))
    rate_pct = max(92, min(108, rate_pct))
    edge_rate = f"{rate_pct - 100:+d}%"
    pause_ms = int(profile.get("pause_ms", 220))
    pause_ms = max(160, min(340, pause_ms))

    lines = [line.strip() for line in text.split("\n") if line.strip()]
    parts: list[str] = []
    for i, line in enumerate(lines):
        escaped = xml_escape(line)
        if i > 0:
            prev_end = lines[i - 1][-1:] if lines[i - 1] else "."
            break_ms = pause_ms
            if prev_end in {"?", "!"}:
                break_ms = min(420, pause_ms + 90)
            elif prev_end == ",":
                break_ms = max(130, pause_ms - 70)

            is_topic_shift = len(line) < 72 and not line[-1:] in {".", "!", "?", ","}
            if is_topic_shift:
                break_ms = min(460, break_ms + 60)
            parts.append(f'<break time="{break_ms}ms"/>')
        parts.append(escaped)
    body = " ".join(parts)
    return (
        f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
        f'xml:lang="{locale}">'
        f'<voice name="{voice}">'
        f'<prosody rate="{edge_rate}">'
        f'{body}'
        f'</prosody>'
        f'</voice>'
        f'</speak>'
    )


def _convert_to_wav(input_audio: Path, out_wav: Path, sample_rate: int) -> bool:
    try:
        ffmpeg_cmd = shutil.which("ffmpeg")
        if not ffmpeg_cmd:
            local_app = os.environ.get("LOCALAPPDATA")
            if local_app:
                base = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
                if base.exists():
                    candidate = next(base.rglob("ffmpeg.exe"), None)
                    if candidate:
                        ffmpeg_cmd = str(candidate)
        ffmpeg_cmd = ffmpeg_cmd or "ffmpeg"

        proc = subprocess.run(
            [
                ffmpeg_cmd,
                "-y",
                "-i",
                str(input_audio),
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                str(out_wav),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        return proc.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 4096
    except Exception:
        return False


def _synthesize_tts_audio(
    text: str,
    out_wav: Path,
    tts_engine: str,
    tts_voice_name: str | None,
    tts_gender: str | None,
    tts_locale: str | None,
    piper_model_path: str | None,
    piper_exe: str,
    coqui_python_cmd: str,
    coqui_model_name: str,
    coqui_speaker_wav: str | None,
    coqui_language: str,
    sample_rate: int,
    prosody_profile: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    requested_tts_engine = tts_engine
    text = _prepare_tts_text(text, prosody_profile)
    profile = _load_voice_profile(VOICE_PROFILE_PATH)
    coqui_python_cmd = _resolve_coqui_python_cmd(coqui_python_cmd)
    piper_model_path = _resolve_piper_model_path(piper_model_path)

    if tts_engine == "piper" and piper_model_path:
        try:
            piper_cmd = [piper_exe, "--model", piper_model_path, "--output_file", str(out_wav)]
            piper_cfg = f"{piper_model_path}.json"
            if Path(piper_cfg).exists():
                piper_cmd.extend(["--config", piper_cfg])
            proc = subprocess.run(
                piper_cmd,
                input=text,
                text=True,
                capture_output=True,
                timeout=180,
            )
            if proc.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 0:
                observed = _estimate_wpm_from_wav(text, out_wav)
                profile = _adapt_voice_profile(profile, observed)
                _save_voice_profile(VOICE_PROFILE_PATH, profile)
                return True, "piper"
        except Exception:
            pass

    # If Piper was explicitly requested but is unavailable/crashing, continue
    # with a fast fallback chain (edge -> sapi -> pyttsx3), skipping Coqui
    # heavyweight initialization in this recovery path.
    if requested_tts_engine == "piper":
        tts_engine = "edge"

    # Optional Coqui XTTS (offline pretrained neural TTS in dedicated env)
    if tts_engine in {"coqui", "fallback"}:
        try:
            base_chunks = _split_text_for_neural_tts(text, max_chars=180)
            pending_chunks: list[str] = list(base_chunks or [text])
            coqui_outputs: list[Path] = []
            chunk_idx = 0

            while pending_chunks:
                chunk = pending_chunks.pop(0).strip()
                if not chunk:
                    continue

                chunk_out = out_wav if len(base_chunks) <= 1 and not pending_chunks and not coqui_outputs else out_wav.with_name(f"{out_wav.stem}.coqui_{chunk_idx:02d}.wav")
                coqui_cmd = [
                    coqui_python_cmd,
                    "-m",
                    "src.scripts.coqui_infer",
                    "--model-name",
                    coqui_model_name,
                    "--text",
                    chunk,
                    "--out-wav",
                    str(chunk_out),
                    "--language",
                    coqui_language,
                ]
                if coqui_speaker_wav:
                    coqui_cmd.extend(["--speaker-wav", coqui_speaker_wav])

                try:
                    proc = subprocess.run(coqui_cmd, capture_output=True, text=True, timeout=420)
                except subprocess.TimeoutExpired:
                    if len(chunk) >= 120:
                        midpoint = len(chunk) // 2
                        split_candidates = [
                            chunk.rfind(". ", 0, midpoint),
                            chunk.rfind("; ", 0, midpoint),
                            chunk.rfind(", ", 0, midpoint),
                        ]
                        split_at = max(split_candidates)
                        if split_at < 40:
                            split_at = midpoint
                        left = chunk[:split_at].strip()
                        right = chunk[split_at:].strip()
                        if left and right:
                            pending_chunks.insert(0, right)
                            pending_chunks.insert(0, left)
                            continue
                    raise RuntimeError("Coqui XTTS timeout")

                if proc.returncode != 0 or not chunk_out.exists() or chunk_out.stat().st_size <= 4096:
                    raise RuntimeError(proc.stderr or proc.stdout or "Coqui XTTS failed")
                coqui_outputs.append(chunk_out)
                chunk_idx += 1

            if len(coqui_outputs) > 1:
                if not _concat_wav_segments(coqui_outputs, out_wav):
                    if not _concat_wav_segments_ffmpeg(coqui_outputs, out_wav, sample_rate):
                        raise RuntimeError("Unable to concatenate Coqui XTTS chunks")
                for chunk_out in coqui_outputs:
                    try:
                        chunk_out.unlink(missing_ok=True)
                    except Exception:
                        pass

            if out_wav.exists() and out_wav.stat().st_size > 4096:
                try:
                    observed = _estimate_wpm_from_wav(text, out_wav)
                    profile = _adapt_voice_profile(profile, observed)
                    _save_voice_profile(VOICE_PROFILE_PATH, profile)
                except Exception:
                    pass
                return True, "coqui_xtts"
        except Exception as exc:
            print(f"[TTS] Coqui XTTS failed, fallback active: {exc}")
            pass

    # Optional Edge Neural TTS (much less robotic than SAPI)
    if tts_engine in {"edge", "fallback"} and EDGE_TTS_AVAILABLE:
        try:
            edge_voice = _select_edge_voice(tts_locale, tts_gender)
            tmp_mp3 = out_wav.with_suffix(".edge.mp3")
            # Build SSML with natural paragraph breaks; let the neural voice
            # handle its own prosody — artificial rate/pitch hurts naturalness
            edge_ssml = _build_edge_ssml(text, edge_voice)

            async def _edge_speak() -> None:
                communicate = edge_tts.Communicate(
                    text=edge_ssml,
                    voice=edge_voice,
                )
                await asyncio.wait_for(communicate.save(str(tmp_mp3)), timeout=120)

            # Edge TTS can deadlock when run concurrently in a thread pool.
            # Serialize all Edge calls process-wide to keep generation stable.
            with EDGE_TTS_LOCK:
                asyncio.run(_edge_speak())

            if tmp_mp3.exists() and tmp_mp3.stat().st_size > 4096:
                if _convert_to_wav(tmp_mp3, out_wav, sample_rate):
                    observed = _estimate_wpm_from_wav(text, out_wav)
                    profile = _adapt_voice_profile(profile, observed)
                    _save_voice_profile(VOICE_PROFILE_PATH, profile)
                    try:
                        tmp_mp3.unlink(missing_ok=True)
                    except Exception:
                        pass
                    return True, f"edge_tts:{edge_voice}"
        except Exception:
            pass

    # Fallback 1: native Windows SAPI via PowerShell (offline, no API)
    try:
        text_path = out_wav.with_suffix(".tts.txt")
        text_path.write_text(text, encoding="utf-8")

        text_arg = str(text_path).replace("'", "''")
        out_arg = str(out_wav).replace("'", "''")
        sapi_rate = int(profile.get("sapi_rate", 0)) + int((prosody_profile or {}).get("sapi_rate_delta", 0))
        sapi_rate = max(-10, min(10, sapi_rate))
        voice_name_arg = (tts_voice_name or "").replace("'", "''")
        voice_gender_arg = (tts_gender or "").replace("'", "''").lower()
        voice_locale_arg = (tts_locale or "fr").replace("'", "''")
        ssml_text_path = out_wav.with_suffix(".tts.ssml")
        ssml_text_path.write_text(_build_ssml_text(text, prosody_profile), encoding="utf-8")
        ssml_arg = str(ssml_text_path).replace("'", "''")

        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$voices = $s.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo }; "
            f"$voiceName = '{voice_name_arg}'; "
            f"$voiceGender = '{voice_gender_arg}'; "
            f"$voiceLocale = '{voice_locale_arg}'; "
            "$selected = $null; "
            "if ($voiceName) { $selected = $voices | Where-Object { $_.Name -like ('*' + $voiceName + '*') } | Select-Object -First 1 }; "
            "if (-not $selected -and $voiceGender) { $selected = $voices | Where-Object { $_.Gender.ToString().ToLower() -eq $voiceGender -and (!$voiceLocale -or $_.Culture.Name -like ($voiceLocale + '*')) } | Select-Object -First 1 }; "
            "if (-not $selected -and $voiceLocale) { $selected = $voices | Where-Object { $_.Culture.Name -like ($voiceLocale + '*') } | Select-Object -First 1 }; "
            "if ($selected) { $s.SelectVoice($selected.Name) }; "
            f"$s.Rate = {sapi_rate}; "
            f"$txt = Get-Content -Encoding UTF8 -Raw '{text_arg}'; "
            f"$ssml = Get-Content -Encoding UTF8 -Raw '{ssml_arg}'; "
            f"$s.SetOutputToWaveFile('{out_arg}'); "
            "try { $s.SpeakSsml($ssml) } catch { $s.Speak($txt) }; "
            "$s.Dispose();"
        )

        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=180,
        )

        try:
            text_path.unlink(missing_ok=True)
            ssml_text_path.unlink(missing_ok=True)
        except Exception:
            pass

        if proc.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 4096:
            observed = _estimate_wpm_from_wav(text, out_wav)
            profile = _adapt_voice_profile(profile, observed)
            _save_voice_profile(VOICE_PROFILE_PATH, profile)
            return True, "windows_sapi_fallback"
    except Exception:
        pass

    # Fallback 2: pyttsx3 (offline local TTS)
    if PYTTSX3_AVAILABLE:
        try:
            engine = pyttsx3.init()
            py_rate = int(profile.get("pyttsx3_rate", 170)) + int((prosody_profile or {}).get("pyttsx3_rate_delta", 0))
            engine.setProperty("rate", max(100, min(230, py_rate)))
            _select_pyttsx3_voice(engine, tts_voice_name, tts_gender, tts_locale)
            engine.save_to_file(text, str(out_wav))
            engine.runAndWait()

            # Some drivers flush asynchronously; allow short wait.
            for _ in range(20):
                if out_wav.exists() and out_wav.stat().st_size > 4096:
                    observed = _estimate_wpm_from_wav(text, out_wav)
                    profile = _adapt_voice_profile(profile, observed)
                    _save_voice_profile(VOICE_PROFILE_PATH, profile)
                    return True, "pyttsx3_fallback"
                time.sleep(0.1)
        except Exception:
            pass

    # Last resort: silence (never return noisy tone)
    try:
        import wave
        duration_sec = max(2.0, min(25.0, len(text) / 22.0))
        num_samples = int(sample_rate * duration_sec)
        silence = b"\x00\x00" * num_samples
        with wave.open(str(out_wav), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(silence)
        return True, "silence_fallback"
    except Exception:
        return False, "tts_failed"


# ---------------------------------------------------------------------------
# AVATAR GENERATION (local, no API)
# ---------------------------------------------------------------------------

def _generate_placeholder_avatar(avatar_path: Path, width: int = 1280, height: int = 720) -> None:
    """Generate a simple AI coach avatar image locally using PIL."""
    if not PIL_AVAILABLE:
        return  # Silently skip if PIL not available
    
    try:
        avatar_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create image with gradient background (blue → purple)
        img = Image.new("RGB", (width, height), color=(20, 30, 80))
        draw = ImageDraw.Draw(img, "RGBA")
        
        # Gradient overlay
        for y in range(height):
            r = int(20 + (40 * y / height))
            g = int(30 + (50 * y / height))
            b = int(80 + (100 * y / height))
            draw.line([(0, y), (width, y)], fill=(r, g, b))
        
        # Draw a simple head circle (avatar placeholder)
        head_x, head_y = width // 2, height // 3
        head_radius = 80
        draw.ellipse(
            [(head_x - head_radius, head_y - head_radius),
             (head_x + head_radius, head_y + head_radius)],
            fill=(200, 170, 140),  # skin tone
            outline=(150, 100, 70),
            width=3
        )
        
        # Draw eyes
        eye_y = head_y - 20
        for eye_x in [head_x - 30, head_x + 30]:
            draw.ellipse(
                [(eye_x - 10, eye_y - 10), (eye_x + 10, eye_y + 10)],
                fill=(50, 50, 50)
            )
            # Pupil
            draw.ellipse(
                [(eye_x - 5, eye_y - 5), (eye_x + 5, eye_y + 5)],
                fill=(0, 0, 0)
            )
        
        # Draw mouth (smile)
        mouth_y = head_y + 30
        draw.arc(
            [(head_x - 25, mouth_y), (head_x + 25, mouth_y + 20)],
            0, 180,
            fill=(100, 50, 50),
            width=3
        )
        
        # Add text label
        try:
            # Try to use a nice font, fallback to default
            font = ImageFont.truetype("arial.ttf", 40)
        except Exception:
            font = ImageFont.load_default()
        
        text = "AI COACH"
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_x = (width - text_width) // 2
        text_y = height - 120
        
        # Draw text with shadow
        draw.text((text_x + 2, text_y + 2), text, font=font, fill=(0, 0, 0))
        draw.text((text_x, text_y), text, font=font, fill=(200, 200, 255))
        
        img.save(str(avatar_path), "PNG")
        print(f"Generated placeholder avatar: {avatar_path}")
    except Exception as e:
        print(f"Warning: Could not generate avatar: {e}")


def _create_animated_talking_head_video(
    avatar_path: Path,
    audio_path: Path,
    out_mp4: Path,
    ffmpeg_exe: str,
) -> bool:
    """Create an animated talking head video with subtle movements (zoom, pan, breathing effect)."""
    try:
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        
        # Build FFmpeg command for clean animation
        cmd = [
            ffmpeg_exe,
            "-y",
            "-loop", "1",
            "-i", str(avatar_path),
            "-i", str(audio_path),
            "-vf", "scale=1280:720,pad=1280:720:(ow-iw)/2:(oh-ih)/2",
            "-c:v", "libx264",
            "-preset", "medium",
            "-b:v", "2500k",
            "-c:a", "aac",
            "-b:a", "192k",
            "-pix_fmt", "yuv420p",
            "-shortest",
            str(out_mp4),
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        
        if result.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 1000000:
            return True
        return False
    except Exception:
        return False


def _render_coach_video(
    avatar_path: Path,
    contextual_video_path: Path | None,
    audio_path: Path,
    out_mp4: Path,
    lipsync_engine: str,
    wav2lip_python_cmd: str,
    wav2lip_inference_path: str | None,
    wav2lip_checkpoint_path: str | None,
    sadtalker_python_cmd: str,
    sadtalker_inference_path: str | None,
    ffmpeg_exe: str,
) -> tuple[bool, str]:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    video_suffixes = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
    tuned_coach_box = ["130", "610", "150", "570"]

    def _find_default_coach_video() -> Path | None:
        if contextual_video_path and contextual_video_path.exists() and contextual_video_path.stat().st_size > 0:
            return contextual_video_path

        preferred_assets = [
            PROJECT_ROOT / "data" / "assets" / "coach_base_video.mp4",
            PROJECT_ROOT / "data" / "assets" / "coach_video.mp4",
        ]
        for candidate in preferred_assets:
            if candidate.exists() and candidate.stat().st_size > 0:
                return candidate
        return None

    requested_placeholder = avatar_path.name in {
        "jury_avatar.png",
        "coach_face_realistic.png",
        "coach_avatar.png",
    }
    discovered_video = _find_default_coach_video() if requested_placeholder else None
    if discovered_video is not None:
        avatar_path = discovered_video

    # Prefer a realistic local coach portrait over the old smiley placeholder.
    if not avatar_path.exists():
        realistic_avatar = PROJECT_ROOT / "data" / "assets" / "coach_face_realistic.png"
        if realistic_avatar.exists():
            avatar_path = realistic_avatar
        else:
            _generate_placeholder_avatar(avatar_path)

    if avatar_path.name == "jury_avatar.png":
        realistic_avatar = PROJECT_ROOT / "data" / "assets" / "coach_face_realistic.png"
        if realistic_avatar.exists():
            avatar_path = realistic_avatar

    default_coach_candidates = {
        (PROJECT_ROOT / "data" / "assets" / "coach_base_video.mp4").resolve(),
        (PROJECT_ROOT / "data" / "assets" / "coach_video.mp4").resolve(),
    }
    if discovered_video is not None:
        default_coach_candidates.add(discovered_video.resolve())
    if contextual_video_path is not None:
        try:
            default_coach_candidates.add(contextual_video_path.resolve())
        except OSError:
            pass
    is_project_coach_video = False
    if avatar_path.exists() and avatar_path.suffix.lower() in video_suffixes:
        try:
            is_project_coach_video = avatar_path.resolve() in default_coach_candidates
        except OSError:
            is_project_coach_video = False

    wav2lip_ready = bool(
        wav2lip_inference_path and wav2lip_checkpoint_path and avatar_path.exists()
    )

    # Optional Wav2Lip integration.
    # Important: on the project base coach video, Wav2Lip can produce oversized/dislocated lips.
    # In auto mode we prefer the stable ffmpeg_source_video path for that specific source.
    should_try_wav2lip = (
        lipsync_engine == "wav2lip"
        or (lipsync_engine == "auto" and not is_project_coach_video)
    )
    if should_try_wav2lip and wav2lip_ready:
        try:
            face_abs = str(avatar_path.resolve())
            audio_abs = str(audio_path.resolve())
            out_abs = str(out_mp4.resolve())
            ckpt_abs = str(Path(wav2lip_checkpoint_path).resolve())
            wav2lip_py_abs = str(Path(wav2lip_python_cmd).resolve())
            wav2lip_infer_abs = str(Path(wav2lip_inference_path).resolve())

            attempts: list[list[str]] = []

            # Prefer dynamic auto-box first; fixed boxes are brittle across videos
            # and can cause "giant lips" when framing changes.
            if is_project_coach_video:
                attempts.append(
                    [
                        wav2lip_py_abs,
                        wav2lip_infer_abs,
                        "--face", face_abs,
                        "--audio", audio_abs,
                        "--checkpoint_path", ckpt_abs,
                        "--outfile", out_abs,
                        "--auto_box_frames", "32",
                    ]
                )
                attempts.append(
                    [
                        wav2lip_py_abs,
                        wav2lip_infer_abs,
                        "--face", face_abs,
                        "--audio", audio_abs,
                        "--checkpoint_path", ckpt_abs,
                        "--outfile", out_abs,
                        "--box", *tuned_coach_box,
                        "--nosmooth",
                        "--resize_factor", "2",
                        "--pads", "0", "20", "0", "0",
                    ]
                )
            else:
                attempts.append(
                    [
                        wav2lip_py_abs,
                        wav2lip_infer_abs,
                        "--face", face_abs,
                        "--audio", audio_abs,
                        "--checkpoint_path", ckpt_abs,
                        "--outfile", out_abs,
                        "--auto_box_frames", "32",
                        "--resize_factor", "2",
                        "--pads", "0", "20", "0", "0",
                    ]
                )

            for cmd in attempts:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=900,
                    cwd=str(Path(wav2lip_infer_abs).parent),
                )
                if out_mp4.exists() and out_mp4.stat().st_size > 0:
                    return True, "wav2lip"
        except Exception:
            pass

    # Optional SadTalker integration (best effort)
    if (
        lipsync_engine == "sadtalker"
        and sadtalker_inference_path
        and avatar_path.exists()
        and avatar_path.suffix.lower() not in video_suffixes
    ):
        try:
            cmd = [
                sadtalker_python_cmd,
                sadtalker_inference_path,
                "--source_image", str(avatar_path),
                "--driven_audio", str(audio_path),
                "--result_dir", str(out_mp4.parent),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            if proc.returncode == 0:
                candidates = sorted(
                    out_mp4.parent.rglob("*.mp4"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                for candidate in candidates:
                    if candidate.resolve() == out_mp4.resolve():
                        continue
                    if candidate.stat().st_size > 0:
                        shutil.copy2(candidate, out_mp4)
                        if out_mp4.exists() and out_mp4.stat().st_size > 0:
                            return True, "sadtalker"
        except Exception:
            pass

    # Animated avatar video via ffmpeg: subtle motion + audio waveform overlay
    try:
        if avatar_path.exists() and avatar_path.suffix.lower() in video_suffixes:
            animated_filter = (
                "[0:v]"
                "fps=25,"
                "scale=1280:720:force_original_aspect_ratio=increase,"
                "crop=1280:720,"
                "eq=saturation=1.04:contrast=1.02:brightness=0.01,"
                "format=yuv420p[bg];"
                "[1:a]"
                "showwaves=s=1180x120:mode=cline:colors=0x43d3ff@0.70:scale=sqrt,"
                "format=rgba[sw];"
                "[bg][sw]overlay=x=(W-w)/2:y=H-h-28:format=auto[v]"
            )
            cmd = [
                ffmpeg_exe,
                "-y",
                "-stream_loop", "-1",
                "-i", str(avatar_path),
                "-i", str(audio_path),
                "-filter_complex", animated_filter,
                "-map", "[v]",
                "-map", "1:a",
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "21",
                "-c:a", "aac",
                "-b:a", "160k",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                "-shortest",
                str(out_mp4),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if proc.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 0:
                return True, "ffmpeg_source_video"

            simple_video_cmd = [
                ffmpeg_exe,
                "-y",
                "-stream_loop", "-1",
                "-i", str(avatar_path),
                "-i", str(audio_path),
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "22",
                "-c:a", "aac",
                "-b:a", "160k",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                "-shortest",
                str(out_mp4),
            ]
            subprocess.run(simple_video_cmd, capture_output=True, text=True, timeout=240)
            if out_mp4.exists() and out_mp4.stat().st_size > 0:
                return True, "ffmpeg_source_video_mux"

        if avatar_path.exists():
            animated_filter = (
                "[0:v]"
                "scale=1280:720:force_original_aspect_ratio=increase,"
                "crop=1280:720,"
                "zoompan=z='if(lte(zoom,1.0),1.0,min(zoom+0.00045,1.08))':"
                "d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                "s=1280x720:fps=25,"
                "eq=saturation=1.08:contrast=1.03:brightness=0.01,"
                "format=yuv420p[bg];"
                "[1:a]"
                "showwaves=s=1280x170:mode=cline:colors=0x43d3ff@0.85:scale=sqrt,"
                "format=rgba[sw];"
                "[bg][sw]overlay=x=0:y=H-h-24:format=auto[v]"
            )
            cmd = [
                ffmpeg_exe,
                "-y",
                "-loop", "1",
                "-i", str(avatar_path),
                "-i", str(audio_path),
                "-filter_complex", animated_filter,
                "-map", "[v]",
                "-map", "1:a",
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "22",
                "-c:a", "aac",
                "-b:a", "160k",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                "-shortest",
                str(out_mp4),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
            if proc.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 0:
                return True, "ffmpeg_avatar_animated"

            # fallback to legacy static image mux if advanced filters are unavailable
            legacy_cmd = [
                ffmpeg_exe,
                "-y",
                "-loop", "1",
                "-i", str(avatar_path),
                "-i", str(audio_path),
                "-c:v", "libx264",
                "-tune", "stillimage",
                "-c:a", "aac",
                "-b:a", "192k",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                "-shortest",
                str(out_mp4),
            ]
            subprocess.run(legacy_cmd, capture_output=True, text=True, timeout=120)
            if out_mp4.exists() and out_mp4.stat().st_size > 0:
                return True, "ffmpeg_avatar_mux"

        # no avatar: generate dynamic black background with waveform
        cmd = [
            ffmpeg_exe,
            "-y",
            "-f", "lavfi",
            "-i", "color=c=black:s=1280x720:r=25",
            "-i", str(audio_path),
            "-filter_complex",
            "[0:v]format=yuv420p[bg];"
            "[1:a]showwaves=s=1280x170:mode=cline:colors=0x43d3ff@0.85:scale=sqrt,format=rgba[sw];"
            "[bg][sw]overlay=x=0:y=H-h-24:format=auto[v]",
            "-map", "[v]",
            "-map", "1:a",
            "-c:v", "libx264",
            "-c:a", "aac",
            "-movflags", "+faststart",
            "-shortest",
            str(out_mp4),
        ]
        subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if out_mp4.exists() and out_mp4.stat().st_size > 0:
            return True, "ffmpeg_wave_video"
    except Exception:
        pass

    return False, "video_generation_failed"


# ---------------------------------------------------------------------------
# STEP 1 — Quality filter
# ---------------------------------------------------------------------------

def _quality_filter(
    transcript: dict[str, Any],
    duration: float,
    min_words: int,
    max_no_speech_prob: float,
    min_avg_logprob: float,
    min_speech_ratio: float,
) -> QualityReport:
    text = str(transcript.get("text", "")).strip()
    segments: list[dict[str, Any]] = transcript.get("segments", []) or []

    words = _word_count(text)
    minutes = max(duration / 60.0, 0.001)
    wpm = words / minutes

    if not segments:
        speech_ratio = 0.0
        avg_no_speech = 1.0
        avg_logprob = -9.9
    else:
        total_speech = sum(
            max(0.0, float(s.get("end", 0)) - float(s.get("start", 0)))
            for s in segments
        )
        speech_ratio = total_speech / max(duration, 1.0)
        avg_no_speech = sum(float(s.get("no_speech_prob", 0)) for s in segments) / len(segments)
        avg_logprob = sum(float(s.get("avg_logprob", -9.9)) for s in segments) / len(segments)

    if words < min_words:
        return QualityReport(False, f"too_few_words ({words}<{min_words})",
                             words, round(wpm, 1), round(avg_no_speech, 3),
                             round(avg_logprob, 3), round(speech_ratio, 3))
    if avg_no_speech > max_no_speech_prob:
        return QualityReport(False, f"high_no_speech_prob ({avg_no_speech:.2f}>{max_no_speech_prob})",
                             words, round(wpm, 1), round(avg_no_speech, 3),
                             round(avg_logprob, 3), round(speech_ratio, 3))
    if avg_logprob < min_avg_logprob:
        return QualityReport(False, f"low_audio_quality (logprob {avg_logprob:.2f}<{min_avg_logprob})",
                             words, round(wpm, 1), round(avg_no_speech, 3),
                             round(avg_logprob, 3), round(speech_ratio, 3))
    if speech_ratio < min_speech_ratio:
        return QualityReport(False, f"low_speech_ratio ({speech_ratio:.2f}<{min_speech_ratio})",
                             words, round(wpm, 1), round(avg_no_speech, 3),
                             round(avg_logprob, 3), round(speech_ratio, 3))

    return QualityReport(True, "passed", words, round(wpm, 1),
                         round(avg_no_speech, 3), round(avg_logprob, 3),
                         round(speech_ratio, 3))


# ---------------------------------------------------------------------------
# STEP 2 — Auto-segmentation (7-phase keyword-density)
# ---------------------------------------------------------------------------

def _score_segment(text: str, phase: str) -> float:
    """Keyword-density score for one Whisper segment against one phase."""
    lower = text.lower()
    total = 0.0
    for kw, weight in PHASE_KEYWORDS[phase]:
        if kw in lower:
            total += weight
    return total


def _auto_segment_phases(
    segments: list[dict[str, Any]], duration: float
) -> list[dict[str, Any]]:
    """
    For each phase find the time window where its keyword-density is highest,
    then resolve overlapping intervals into ordered, non-overlapping spans.
    Falls back to equal-time split when no keywords are found.
    """
    if not segments:
        step = max(duration / len(SEVEN_PHASES), 1.0)
        return [
            {"label": p, "start_sec": round(i * step, 2),
             "end_sec": round(min((i + 1) * step, duration), 2),
             "confidence": 0.0, "source": "equal_fallback"}
            for i, p in enumerate(SEVEN_PHASES)
        ]

    # Build a score matrix: segments × phases
    matrix: list[list[float]] = []
    for seg in segments:
        row = [_score_segment(str(seg.get("text", "")), ph) for ph in SEVEN_PHASES]
        matrix.append(row)

    # For each phase, find the segment with maximum score (peak anchor)
    anchors: list[tuple[str, float, float]] = []  # (phase, start, confidence)
    for ph_idx, phase in enumerate(SEVEN_PHASES):
        scores = [matrix[s_idx][ph_idx] for s_idx in range(len(segments))]
        best_idx = int(max(range(len(scores)), key=lambda i: scores[i]))
        best_score = scores[best_idx]
        seg_start = float(segments[best_idx].get("start", 0.0))
        anchors.append((phase, seg_start, best_score))

    # Sort anchors by time; assign labels in temporal order (respect narrative flow)
    anchors.sort(key=lambda x: x[1])

    # Build final spans (clip to [0, duration])
    result: list[dict[str, Any]] = []
    for i, (phase, start, conf) in enumerate(anchors):
        end = anchors[i + 1][1] if i + 1 < len(anchors) else duration
        end = max(end, start + 0.5)   # guarantee positive width
        result.append({
            "label": phase,
            "start_sec": round(start, 2),
            "end_sec": round(min(end, duration), 2),
            "confidence": round(conf, 3),
            "source": "keyword_density" if conf > 0 else "keyword_density_fallback",
        })

    return result


# ---------------------------------------------------------------------------
# STEP 3 — Auto-scoring from objective signals
# ---------------------------------------------------------------------------

def _compute_audio_energy(audio_path: Path) -> float:
    """RMS amplitude of the full waveform → [0, 100] energy score."""
    try:
        import wave

        with wave.open(str(audio_path), "rb") as wav_file:
            frames = wav_file.readframes(wav_file.getnframes())
            if not frames:
                return 50.0
            waveform = torch.frombuffer(frames, dtype=torch.int16).float()
            if wav_file.getnchannels() > 1:
                waveform = waveform.view(-1, wav_file.getnchannels()).mean(dim=1)
            waveform = waveform / 32768.0
        rms = float(torch.sqrt(torch.mean(waveform ** 2)))
        # Typical speech RMS is 0.02–0.15; map to [0,100]
        score = min(100.0, max(0.0, rms * 600.0))
        return round(score, 2)
    except Exception:
        return 50.0  # safe default


def _auto_scores(
    transcript: dict[str, Any],
    audio_path: Path,
    sections: list[dict[str, Any]],
    qr: QualityReport,
) -> AutoScores:
    # --- Clarity: Whisper avg_logprob in [-2, 0] → [0, 100] ---
    # logprob = 0 → perfect, logprob = -2 → very noisy
    logprob_clamp = max(-2.0, min(0.0, qr.avg_logprob))
    clarity = round((logprob_clamp + 2.0) / 2.0 * 100.0, 2)

    # --- Speech rate: optimal band 110–170 wpm ---
    wpm = qr.wpm
    if 110 <= wpm <= 170:
        speech_rate = 100.0
    elif wpm < 110:
        speech_rate = max(35.0, 100.0 - (110 - wpm) * 1.2)
    else:
        speech_rate = max(35.0, 100.0 - (wpm - 170) * 0.8)
    speech_rate = round(speech_rate, 2)

    # --- Energy: audio RMS ---
    energy = _compute_audio_energy(audio_path)

    # --- Structure: fraction of 7 phases detected with confidence > 0 ---
    detected = sum(1 for s in sections if s.get("confidence", 0) > 0)
    structure = round(min(100.0, (detected / len(SEVEN_PHASES)) * 100.0), 2)

    # --- Confidence: composite of clarity + energy ---
    confidence = round(0.6 * clarity + 0.4 * energy, 2)

    return AutoScores(
        clarity=clarity,
        speech_rate=speech_rate,
        energy=energy,
        structure=structure,
        confidence=confidence,
    )


def _build_labels(
    transcript: dict[str, Any],
    scores: AutoScores,
    qr: QualityReport,
    content: ContentScores | None = None,
) -> dict[str, Any]:
    text = str(transcript.get("text", "")).lower()

    # general_scores: [clarity, structure, impact, confidence]
    # impact = proxy from energy + speech_rate
    impact = round(0.5 * scores.energy + 0.5 * scores.speech_rate, 2)
    general_scores = [scores.clarity, scores.structure, impact, scores.confidence]

    filler_terms = ["um", "uh", "you know", "like"]
    filler_hits = sum(text.count(t) for t in filler_terms)

    general_tags = [
        int(qr.wpm > 175),        # fast_speech
        int(filler_hits >= 6),     # filler_words
        0,                         # poor_eye_contact – not measurable from audio
        0,                         # closed_posture   – not measurable from audio
    ]

    has_ask = any(kw in text for kw, _ in PHASE_KEYWORDS["ask"])
    has_market = any(kw in text for kw, _ in PHASE_KEYWORDS["market"])
    has_problem = any(kw in text for kw, _ in PHASE_KEYWORDS["problem"])
    has_solution = any(kw in text for kw, _ in PHASE_KEYWORDS["solution"])

    # Form score (delivery quality only)
    form_score = round(0.30 * scores.structure + 0.30 * impact + 0.40 * scores.confidence, 2)

    # Vertical score: 40% form + 60% substance (YC cares about content above all)
    if content is not None:
        vertical_score = round(0.40 * form_score + 0.60 * content.substance_score, 2)
    else:
        vertical_score = form_score

    vertical_tags = [
        int(not (has_problem and has_solution)),   # off_topic
        int(not (has_market)),                     # weak_argument
        int(not has_ask),                          # low_persuasion
    ]

    return {
        "general_scores": [round(v, 2) for v in general_scores],
        "general_tags": general_tags,
        "form_score": round(form_score, 2),
        "vertical_score": vertical_score,
        "vertical_tags": vertical_tags,
    }


# ---------------------------------------------------------------------------
# STEP 4 — Single-URL processor
# ---------------------------------------------------------------------------

def _process_url(
    url: str,
    index: int,
    total: int,
    raw_root: Path,
    vertical: str,
    asr_model: Any,
    whisper_language: str | None,
    asr_beam_size: int,
    asr_vad_filter: bool,
    sample_rate: int,
    min_words: int,
    max_no_speech_prob: float,
    min_avg_logprob: float,
    min_speech_ratio: float,
    min_free_gb: float,
    agent_mode: bool,
    llm_engine: str,
    ollama_model: str,
    llm_timeout_sec: int,
    tts_engine: str,
    voice_preset: str | None,
    tts_voice_name: str | None,
    tts_gender: str | None,
    tts_locale: str | None,
    piper_model_path: str | None,
    piper_exe: str,
    coqui_python_cmd: str,
    coqui_model_name: str,
    coqui_speaker_wav: str | None,
    coqui_language: str,
    lipsync_engine: str,
    avatar_path: Path,
    ffmpeg_exe: str,
    wav2lip_python_cmd: str,
    wav2lip_inference_path: str | None,
    wav2lip_checkpoint_path: str | None,
    sadtalker_python_cmd: str,
    sadtalker_inference_path: str | None,
) -> PipelineResult:
    tag = f"[{index}/{total}]"

    # --- Get metadata ---
    info = _get_yt_info(url)
    video_id  = str(info.get("id", f"v{index:04d}"))
    title     = str(info.get("title", video_id))
    channel   = str(info.get("channel", info.get("uploader", "unknown")))
    duration  = float(info.get("duration") or 0.0)

    speaker_id = _slugify(channel)
    sample_id  = f"{vertical}_{video_id}"
    sample_dir = raw_root / vertical / speaker_id / sample_id

    # --- Skip if already processed ---
    sample_json_path = sample_dir / f"{sample_id}.sample.json"
    if sample_json_path.exists():
        print(f"{tag} SKIP {sample_id} (already exists)")
        return PipelineResult(url, sample_id, sample_json_path, "skipped", "already_exists")

    free_gb = _check_free_space_gb(raw_root)
    if free_gb < min_free_gb:
        reason = f"low_disk_space ({free_gb:.2f}GB < {min_free_gb:.2f}GB)"
        print(f"{tag} REJECTED {sample_id}: {reason}")
        return PipelineResult(url, sample_id, sample_json_path, "rejected", reason)

    sample_dir.mkdir(parents=True, exist_ok=True)

    # --- Download ---
    print(f"{tag} Downloading  {title[:60]!r}")
    video_path = _download_video(url, sample_dir / "video", ffmpeg_exe)
    audio_path = _download_audio_wav(url, sample_dir / "audio", sample_rate, ffmpeg_exe)

    # --- Transcribe ---
    print(f"{tag} Transcribing ...")
    transcript = _transcribe(asr_model, audio_path, whisper_language, asr_beam_size, asr_vad_filter)
    transcript_text = str(transcript.get("text", "")).strip()
    segments: list[dict[str, Any]] = transcript.get("segments", []) or []
    if duration <= 0.0 and segments:
        duration = float(segments[-1].get("end", 0.0))

    # --- Quality filter ---
    qr = _quality_filter(transcript, duration, min_words, max_no_speech_prob,
                         min_avg_logprob, min_speech_ratio)
    if not qr.passed:
        print(f"{tag} REJECTED {sample_id}: {qr.reason}")
        # Clean up downloads to save disk space
        for p in [video_path, audio_path]:
            try:
                p.unlink()
            except Exception:
                pass
        try:
            sample_dir.rmdir()
        except Exception:
            pass
        return PipelineResult(url, sample_id, sample_json_path, "rejected", qr.reason)

    # --- Auto-segment 7 phases ---
    sections = _auto_segment_phases(segments, duration)

    # --- Content / substance analysis (YC 8 dimensions) ---
    detected_lang = str(transcript.get("language") or "").strip().lower() or None
    content = _content_analysis(transcript_text, lang=detected_lang)

    # --- Auto-score (form) ---
    scores = _auto_scores(transcript, audio_path, sections, qr)
    labels = _build_labels(transcript, scores, qr, content)

    # --- Write transcripts ---
    transcript_txt_path = sample_dir / "transcript.txt"
    transcript_json_path = sample_dir / "transcript.whisper.json"
    transcript_txt_path.write_text(transcript_text + "\n", encoding="utf-8")
    transcript_json_path.write_text(
        json.dumps(transcript, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    nonverbal = _analyze_nonverbal_signals(video_path)
    congruence = _compute_congruence(scores.energy, transcript_text, video_path, nonverbal=nonverbal)
    accelerator_judgment = _compute_accelerator_judgment(content, scores, qr, congruence, nonverbal=nonverbal)
    readiness_gate = _build_readiness_gate(content, scores, congruence, accelerator_judgment, nonverbal)
    prosody_profile = _derive_prosody_profile(scores, qr, congruence)

    agent_payload: dict[str, Any] = {
        "enabled": bool(agent_mode),
        "status": "disabled",
    }

    if agent_mode:
        feedback = _generate_structured_feedback(
            transcript_text=transcript_text,
            engine=llm_engine,
            ollama_model=ollama_model,
            llm_timeout_sec=llm_timeout_sec,
            content=content,
        )
        feedback_script = _build_feedback_script(
            feedback,
            congruence,
            prosody_profile,
            nonverbal_profile=nonverbal,
            readiness_gate=readiness_gate,
        )

        feedback_text_path = sample_dir / "coach_feedback.txt"
        feedback_json_path = sample_dir / "coach_feedback.json"
        coach_audio_path = sample_dir / "coach_audio.wav"
        coach_video_path = sample_dir / "coach_response.mp4"

        # Clean encoding issues before TTS and JSON write
        feedback_script = _clean_encoding(feedback_script)

        # Also clean every text field inside the feedback dict (critical_points,
        # concrete_advice, highlights, next_steps, summary, etc.)
        def _clean_feedback_dict(obj: Any) -> Any:
            if isinstance(obj, str):
                return _clean_encoding(obj)
            if isinstance(obj, list):
                return [_clean_feedback_dict(item) for item in obj]
            if isinstance(obj, dict):
                return {k: _clean_feedback_dict(v) for k, v in obj.items()}
            return obj

        feedback = _clean_feedback_dict(feedback)

        feedback_text_path.write_text(feedback_script + "\n", encoding="utf-8")
        feedback_json_path.write_text(json.dumps(feedback, ensure_ascii=False, indent=2), encoding="utf-8")

        _, tts_used = _synthesize_tts_audio(
            text=feedback_script,
            out_wav=coach_audio_path,
            tts_engine=tts_engine,
            tts_voice_name=tts_voice_name,
            tts_gender=tts_gender,
            tts_locale=tts_locale,
            piper_model_path=piper_model_path,
            piper_exe=piper_exe,
            coqui_python_cmd=coqui_python_cmd,
            coqui_model_name=coqui_model_name,
            coqui_speaker_wav=coqui_speaker_wav or str(audio_path),
            coqui_language=coqui_language,
            sample_rate=sample_rate,
            prosody_profile=prosody_profile,
        )

        # ── Coach audio quality analysis ────────────────────────────────────
        # Analyse l'audio TTS produit : WPM, énergie, variation, silences, ZCR.
        # Met à jour le profil vocal et journalise pour le fine-tuning futur.
        coach_quality: dict[str, Any] = {}
        if coach_audio_path.exists() and coach_audio_path.stat().st_size > 4096:
            coach_quality = _analyze_coach_audio(
                text=feedback_script,
                wav_path=coach_audio_path,
                target_prosody=prosody_profile,
            )
            v_profile = _load_voice_profile(VOICE_PROFILE_PATH)
            v_profile = _update_voice_profile_from_coach_analysis(
                v_profile, coach_quality, target_prosody=prosody_profile
            )
            _save_voice_profile(VOICE_PROFILE_PATH, v_profile)
            _append_coach_quality_log(
                COACH_QUALITY_LOG_PATH, sample_id, coach_quality, tts_used
            )

        video_ok, video_engine = _render_coach_video(
            avatar_path=avatar_path,
            contextual_video_path=video_path,
            audio_path=coach_audio_path,
            out_mp4=coach_video_path,
            lipsync_engine=lipsync_engine,
            wav2lip_python_cmd=wav2lip_python_cmd,
            wav2lip_inference_path=wav2lip_inference_path,
            wav2lip_checkpoint_path=wav2lip_checkpoint_path,
            sadtalker_python_cmd=sadtalker_python_cmd,
            sadtalker_inference_path=sadtalker_inference_path,
            ffmpeg_exe=ffmpeg_exe,
        )

        agent_payload = {
            "enabled": True,
            "status": "ok" if video_ok else "partial",
            "llm_engine": feedback.get("engine", llm_engine),
            "tts_engine": tts_used,
            "voice_preset": voice_preset,
            "tts_voice_name": tts_voice_name,
            "tts_gender": tts_gender,
            "tts_locale": tts_locale,
            "prosody_profile": prosody_profile,
            "video_engine": video_engine,
            "feedback_text_path": _safe_rel(feedback_text_path, Path.cwd()),
            "feedback_json_path": _safe_rel(feedback_json_path, Path.cwd()),
            "coach_audio_path": _safe_rel(coach_audio_path, Path.cwd()),
            "coach_response_path": _safe_rel(coach_video_path, Path.cwd()),
            "coach_audio_quality": coach_quality,
            "feedback_preview": feedback,
        }

    # --- Write .sample.json ---
    metadata: dict[str, Any] = {
        "sample_id": sample_id,
        "speaker_id": speaker_id,
        "vertical": vertical,
        "audio_path": _safe_rel(audio_path, Path.cwd()),
        "video_path": _safe_rel(video_path, Path.cwd()),
        **labels,
        "source": {
            "platform": "youtube",
            "url": url,
            "title": title,
            "channel": channel,
            "youtube_id": video_id,
        },
        "detected_language": detected_lang,
        "training_label": _detect_training_label(title, channel),
        "duration_seconds": round(duration, 2),
        "transcript_text_path": _safe_rel(transcript_txt_path, Path.cwd()),
        "transcript_json_path": _safe_rel(transcript_json_path, Path.cwd()),
        "auto_labeling": {
            "mode": "full_auto",
            "sections": sections,
            "quality": asdict(qr),
            "scores": asdict(scores),
            "congruence": congruence,
            "nonverbal": nonverbal,
            "readiness_gate": readiness_gate,
        },
        "content_analysis": {
            "substance_score": content.substance_score,
            "dimensions": {
                "problem": content.problem,
                "solution": content.solution,
                "market": content.market,
                "traction": content.traction,
                "business_model": content.business_model,
                "team": content.team,
                "ask": content.ask,
                "unique_insight": content.unique_insight,
            },
            "evidence": content.evidence,
            "accelerator_judgment": accelerator_judgment,
        },
        "agent_feedback": agent_payload,
    }
    sample_json_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{tag} OK    {sample_id}  wpm={qr.wpm}  clarity={scores.clarity}  energy={scores.energy}")
    return PipelineResult(url, sample_id, sample_json_path, "ok")


# ---------------------------------------------------------------------------
# STEP 5 — Batch runner (infinite loop over URL list)
# ---------------------------------------------------------------------------

def run_pipeline(
    urls: list[str],
    raw_root: Path,
    vertical: str,
    whisper_model_name: str,
    asr_engine: str,
    asr_compute_type: str,
    whisper_language: str | None,
    asr_beam_size: int,
    asr_vad_filter: bool,
    sample_rate: int,
    device: str,
    min_words: int,
    max_no_speech_prob: float,
    min_avg_logprob: float,
    min_speech_ratio: float,
    min_free_gb: float,
    agent_mode: bool,
    llm_engine: str,
    ollama_model: str,
    llm_timeout_sec: int,
    tts_engine: str,
    voice_preset: str | None,
    tts_voice_name: str | None,
    tts_gender: str | None,
    tts_locale: str | None,
    piper_model_path: str | None,
    piper_exe: str,
    coqui_python_cmd: str,
    coqui_model_name: str,
    coqui_speaker_wav: str | None,
    coqui_language: str,
    lipsync_engine: str,
    avatar_path: Path,
    ffmpeg_exe: str,
    wav2lip_python_cmd: str,
    wav2lip_inference_path: str | None,
    wav2lip_checkpoint_path: str | None,
    sadtalker_python_cmd: str,
    sadtalker_inference_path: str | None,
    log_path: Path,
) -> list[PipelineResult]:
    raw_root.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _resolve_ffmpeg_exe(ffmpeg_exe)
    _ensure_ffmpeg_on_path(ffmpeg_exe)
    whisper_device = device if device in {"cpu", "cuda"} else (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Loading ASR '{asr_engine}:{whisper_model_name}' on {whisper_device}...")
    asr_model = _load_asr_model(whisper_model_name, whisper_device, asr_engine, asr_compute_type)

    batch_log = BatchLog()
    results: list[PipelineResult] = []
    total = len(urls)
    counts: dict[str, int] = {"ok": 0, "skipped": 0, "rejected": 0, "error": 0}

    for idx, url in enumerate(urls, start=1):
        try:
            result = _process_url(
                url=url, index=idx, total=total, raw_root=raw_root,
                vertical=vertical, asr_model=asr_model,
                whisper_language=whisper_language, sample_rate=sample_rate,
                asr_beam_size=asr_beam_size, asr_vad_filter=asr_vad_filter,
                min_words=min_words, max_no_speech_prob=max_no_speech_prob,
                min_avg_logprob=min_avg_logprob, min_speech_ratio=min_speech_ratio,
                min_free_gb=min_free_gb,
                agent_mode=agent_mode,
                llm_engine=llm_engine,
                ollama_model=ollama_model,
                llm_timeout_sec=llm_timeout_sec,
                tts_engine=tts_engine,
                voice_preset=voice_preset,
                tts_voice_name=tts_voice_name,
                tts_gender=tts_gender,
                tts_locale=tts_locale,
                piper_model_path=piper_model_path,
                piper_exe=piper_exe,
                coqui_python_cmd=coqui_python_cmd,
                coqui_model_name=coqui_model_name,
                coqui_speaker_wav=coqui_speaker_wav,
                coqui_language=coqui_language,
                lipsync_engine=lipsync_engine,
                avatar_path=avatar_path,
                ffmpeg_exe=ffmpeg_exe,
                wav2lip_python_cmd=wav2lip_python_cmd,
                wav2lip_inference_path=wav2lip_inference_path,
                wav2lip_checkpoint_path=wav2lip_checkpoint_path,
                sadtalker_python_cmd=sadtalker_python_cmd,
                sadtalker_inference_path=sadtalker_inference_path,
            )
        except Exception as exc:
            print(f"[{idx}/{total}] ERROR {url}: {exc}")
            result = PipelineResult(url, f"error_{idx:04d}", Path(""), "error", str(exc))

        results.append(result)
        counts[result.status] += 1
        batch_log.append(result)
        batch_log.write(log_path)   # flush after every URL (crash-safe)

    print(
        f"\n=== Pipeline done: {counts['ok']} ok | {counts['skipped']} skipped | "
        f"{counts['rejected']} rejected | {counts['error']} errors ==="
    )
    print(f"Log written to: {log_path}")
    return results


def _resolve_urls_for_cycle(
    urls_file: str | None,
    urls: list[str],
    search_query: str | None,
    source_presets: list[str],
    limit: int,
    min_duration_sec: int,
    max_duration_sec: int,
    min_views: int,
) -> list[str]:
    manual_urls = _collect_urls(urls_file, urls)
    preset_queries = _expand_source_presets(
        source_presets,
        _load_named_config(SOURCE_PRESETS_PATH, DEFAULT_SOURCE_PRESETS),
    ) if source_presets else []
    search_queries = ([search_query] if search_query else []) + preset_queries

    discovered_urls: list[str] = []
    if search_queries:
        per_query_limit = max(1, limit // max(1, len(search_queries)))
        for query in search_queries:
            discovered_urls.extend(
                _discover_urls(
                    search_query=query,
                    limit=per_query_limit,
                    min_duration_sec=min_duration_sec,
                    max_duration_sec=max_duration_sec,
                    min_views=min_views,
                )
            )

    merged = manual_urls + discovered_urls
    dedup: list[str] = []
    seen: set[str] = set()

    for url in merged:
        youtube_id = _extract_youtube_id(url) or url
        if youtube_id in seen:
            continue
        seen.add(youtube_id)
        dedup.append(url)

    return dedup


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _apply_train_yaml_env_defaults(config_path: Path | None = None) -> None:
    """Read configs/train.yaml and set env-var defaults for scoring pipeline.

    Only sets vars that are NOT already present in the environment, so explicit
    env vars always win over the YAML configuration.
    """
    if config_path is None:
        config_path = PROJECT_ROOT / "configs" / "train.yaml"
    if not config_path.exists():
        return
    try:
        import yaml as _yaml  # noqa: PLC0415  (local import to avoid hard dependency)
        with config_path.open(encoding="utf-8") as fh:
            cfg = _yaml.safe_load(fh) or {}
        scoring = cfg.get("scoring") or {}
        _env_mapping = {
            "content_scoring_mode": "CONTENT_SCORING_MODE",
            "embedding_model": "CONTENT_EMBED_MODEL",
            "embedding_local_only": "CONTENT_EMBED_LOCAL_ONLY",
        }
        for yaml_key, env_key in _env_mapping.items():
            if yaml_key in scoring and env_key not in os.environ:
                os.environ[env_key] = str(scoring[yaml_key])
    except Exception:
        pass  # YAML unavailable or malformed — silently skip


def main() -> None:
    _apply_train_yaml_env_defaults()
    cli_args = sys.argv[1:]
    parser = argparse.ArgumentParser(
        description="Full-Auto YouTube pipeline -> data/raw (yt-dlp + Whisper local, no API)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--urls-file", default=None,
                        help="Path to txt file with one YouTube URL per line")
    parser.add_argument("--url", action="append", default=[],
                        help="YouTube URL (can be repeated)")
    parser.add_argument("--search", default=None,
                        help="Discovery query, ex: 'startup pitch investor'")
    parser.add_argument("--source-preset", action="append", default=[],
                        help="Named discovery preset: yc, shark_tank, qvma, a16z, dragons_den, coach_train_mix (repeatable)")
    parser.add_argument("--list-source-presets", action="store_true",
                        help="Print available source presets and exit")
    parser.add_argument("--limit", type=int, default=100,
                        help="Max discovered videos per cycle")
    parser.add_argument("--min-duration-sec", type=int, default=MIN_DURATION_SEC_DEFAULT,
                        help="Auto-curation: reject videos shorter than this")
    parser.add_argument("--max-duration-sec", type=int, default=MAX_DURATION_SEC_DEFAULT,
                        help="Auto-curation: reject videos longer than this")
    parser.add_argument("--min-views", type=int, default=MIN_VIEWS_DEFAULT,
                        help="Auto-curation: reject videos with fewer views")
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument("--vertical", default="investor_pitch",
                        choices=["investor_pitch", "job_interview", "student_oral"])
    parser.add_argument("--whisper-model", default="small",
                        help="Whisper model: tiny / base / small / medium / large")
    parser.add_argument("--asr-engine", default="whisper", choices=["whisper", "faster-whisper"],
                        help="ASR backend engine")
    parser.add_argument("--asr-compute-type", default="auto",
                        help="faster-whisper compute type: auto / float16 / int8 / int8_float16")
    parser.add_argument("--asr-beam-size", type=int, default=5,
                        help="ASR beam size")
    parser.add_argument("--asr-vad-filter", action="store_true",
                        help="Enable VAD filtering for faster-whisper")
    parser.add_argument("--whisper-language", default=None,
                        help="Force language code (e.g. en, fr). Auto-detect if omitted.")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--min-words", type=int, default=MIN_WORDS_DEFAULT,
                        help="Reject if transcript has fewer words")
    parser.add_argument("--max-no-speech-prob", type=float, default=MAX_NO_SPEECH_PROB,
                        help="Reject if Whisper no_speech_prob average exceeds this")
    parser.add_argument("--min-avg-logprob", type=float, default=MIN_AVG_LOGPROB,
                        help="Reject if Whisper avg_logprob average is below this")
    parser.add_argument("--min-speech-ratio", type=float, default=MIN_SPEECH_RATIO,
                        help="Reject if speech_seconds/duration_seconds is below this")
    parser.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB_DEFAULT,
                        help="Safety guard: stop/skip downloads when free disk is below this")
    parser.add_argument("--agent-mode", action="store_true",
                        help="Enable local multimodal coach agent (LLM + TTS + response video)")
    parser.add_argument("--llm-engine", default="ollama", choices=["ollama", "fallback"],
                        help="Local strategic reasoning engine")
    parser.add_argument("--ollama-model", default="llama3.1:8b",
                        help="Ollama model name used for structured pitch feedback")
    parser.add_argument("--llm-timeout-sec", type=int, default=120,
                        help="Timeout for one LLM feedback call")
    parser.add_argument("--tts-engine", default="piper", choices=["piper", "coqui", "edge", "fallback"],
                        help="Local TTS engine")
    parser.add_argument("--voice-preset", default=None,
                        help="Named voice preset: fr_female_coach, fr_male_coach, en_female_coach, en_male_coach")
    parser.add_argument("--list-voice-presets", action="store_true",
                        help="Print available voice presets and exit")
    parser.add_argument("--tts-voice-name", default=None,
                        help="Preferred local voice name hint (Windows SAPI / pyttsx3)")
    parser.add_argument("--tts-gender", default=None, choices=["male", "female"],
                        help="Preferred local voice gender when available")
    parser.add_argument("--tts-locale", default=None,
                        help="Preferred local voice locale, ex: fr-FR or en-US")
    parser.add_argument("--piper-model-path", default=None,
                        help="Path to local Piper voice model (.onnx)")
    parser.add_argument("--piper-exe", default="piper",
                        help="Piper executable command")
    parser.add_argument("--coqui-python-cmd", default="python",
                        help="Python command for Coqui runtime (use Python 3.11 venv)")
    parser.add_argument("--coqui-model-name", default="tts_models/multilingual/multi-dataset/xtts_v2",
                        help="Coqui model name (offline pretrained)")
    parser.add_argument("--coqui-speaker-wav", default=None,
                        help="Reference WAV for voice cloning (recommended for realism)")
    parser.add_argument("--coqui-language", default="fr",
                        help="Language code for Coqui synthesis")
    parser.add_argument("--lipsync-engine", default="auto", choices=["wav2lip", "sadtalker", "ffmpeg", "auto"],
                        help="Video response rendering engine (auto = try Wav2Lip then fallback)")
    parser.add_argument("--avatar-path", default="data/assets/coach_face_realistic.png",
                        help="Avatar media used for coach response video (image or source video)")
    parser.add_argument("--ffmpeg-exe", default="ffmpeg",
                        help="ffmpeg executable command")
    parser.add_argument("--wav2lip-python-cmd", default="python",
                        help="Python command for Wav2Lip inference")
    parser.add_argument("--wav2lip-inference-path", default=None,
                        help="Path to Wav2Lip inference.py")
    parser.add_argument("--wav2lip-checkpoint-path", default=None,
                        help="Path to Wav2Lip checkpoint")
    parser.add_argument("--sadtalker-python-cmd", default="python",
                        help="Python command for SadTalker inference")
    parser.add_argument("--sadtalker-inference-path", default=None,
                        help="Path to SadTalker inference script")
    parser.add_argument("--daily-loop", action="store_true",
                        help="Run continuously: process one batch, sleep, then discover again")
    parser.add_argument("--sleep-hours", type=float, default=24.0,
                        help="Sleep duration between daily-loop cycles")
    parser.add_argument("--log-file", default="data/sources/pipeline_log.jsonl",
                        help="JSONL log of all runs (crash-safe, appended per URL)")
    args = parser.parse_args()

    if not args.agent_mode:
        coach_related_flags = {
            "--tts-engine",
            "--lipsync-engine",
            "--llm-engine",
            "--ollama-model",
            "--voice-preset",
            "--coqui-model-name",
            "--coqui-speaker-wav",
            "--wav2lip-inference-path",
            "--sadtalker-inference-path",
        }
        if any(flag in cli_args for flag in coach_related_flags):
            args.agent_mode = True
            print("[info] --agent-mode auto-enabled because coach generation flags were provided.")

    if args.list_source_presets:
        presets = _load_named_config(SOURCE_PRESETS_PATH, DEFAULT_SOURCE_PRESETS)
        for name in sorted(presets):
            print(f"- {name}: {presets[name].get('description', '')}")
        return

    if args.list_voice_presets:
        presets = _load_named_config(VOICE_PRESETS_PATH, DEFAULT_VOICE_PRESETS)
        for name in sorted(presets):
            print(f"- {name}: {presets[name].get('description', '')}")
        return

    voice_cfg = _resolve_voice_config(
        voice_preset=args.voice_preset,
        tts_voice_name=args.tts_voice_name,
        tts_gender=args.tts_gender,
        tts_locale=args.tts_locale,
        piper_model_path=args.piper_model_path,
        coqui_speaker_wav=args.coqui_speaker_wav,
        coqui_language=args.coqui_language,
    )
    coqui_python_cmd = _resolve_coqui_python_cmd(args.coqui_python_cmd)

    # Auto-detect Wav2Lip if requested but not manually configured
    if args.lipsync_engine in {"wav2lip", "auto"} and not args.wav2lip_inference_path:
        wav2lip_venv = PROJECT_ROOT / "Wav2Lip" / "venv"
        wav2lip_infer = PROJECT_ROOT / "Wav2Lip" / "inference.py"
        wav2lip_ckpt = PROJECT_ROOT / "Wav2Lip" / "checkpoints" / "wav2lip_gan.pth"
        if wav2lip_venv.exists() and wav2lip_infer.exists() and wav2lip_ckpt.exists():
            args.wav2lip_python_cmd = str(wav2lip_venv / "Scripts" / "python.exe")
            args.wav2lip_inference_path = str(wav2lip_infer)
            args.wav2lip_checkpoint_path = str(wav2lip_ckpt)
            print(f"[info] Auto-detected Wav2Lip: python={args.wav2lip_python_cmd}, infer={wav2lip_infer}, ckpt={wav2lip_ckpt}")

    cycle_idx = 1
    while True:
        urls = _resolve_urls_for_cycle(
            urls_file=args.urls_file,
            urls=args.url,
            search_query=args.search,
            source_presets=args.source_preset,
            limit=args.limit,
            min_duration_sec=args.min_duration_sec,
            max_duration_sec=args.max_duration_sec,
            min_views=args.min_views,
        )

        if not urls:
            raise SystemExit(
                "No candidate URLs found. Provide --search and/or --url/--urls-file with valid candidates."
            )

        print(f"\n=== Cycle {cycle_idx}: {len(urls)} candidate URLs ===")
        run_pipeline(
            urls=urls,
            raw_root=Path(args.raw_root),
            vertical=args.vertical,
            whisper_model_name=args.whisper_model,
            asr_engine=args.asr_engine,
            asr_compute_type=args.asr_compute_type,
            whisper_language=args.whisper_language,
            asr_beam_size=args.asr_beam_size,
            asr_vad_filter=args.asr_vad_filter,
            sample_rate=args.sample_rate,
            device=args.device,
            min_words=args.min_words,
            max_no_speech_prob=args.max_no_speech_prob,
            min_avg_logprob=args.min_avg_logprob,
            min_speech_ratio=args.min_speech_ratio,
            min_free_gb=args.min_free_gb,
            agent_mode=args.agent_mode,
            llm_engine=args.llm_engine,
            ollama_model=args.ollama_model,
            llm_timeout_sec=args.llm_timeout_sec,
            tts_engine=args.tts_engine,
            voice_preset=voice_cfg.get("voice_preset"),
            tts_voice_name=voice_cfg.get("tts_voice_name"),
            tts_gender=voice_cfg.get("tts_gender"),
            tts_locale=voice_cfg.get("tts_locale"),
            piper_model_path=voice_cfg.get("piper_model_path"),
            piper_exe=args.piper_exe,
            coqui_python_cmd=coqui_python_cmd,
            coqui_model_name=args.coqui_model_name,
            coqui_speaker_wav=voice_cfg.get("coqui_speaker_wav"),
            coqui_language=str(voice_cfg.get("coqui_language") or args.coqui_language),
            lipsync_engine=args.lipsync_engine,
            avatar_path=Path(args.avatar_path),
            ffmpeg_exe=args.ffmpeg_exe,
            wav2lip_python_cmd=args.wav2lip_python_cmd,
            wav2lip_inference_path=args.wav2lip_inference_path,
            wav2lip_checkpoint_path=args.wav2lip_checkpoint_path,
            sadtalker_python_cmd=args.sadtalker_python_cmd,
            sadtalker_inference_path=args.sadtalker_inference_path,
            log_path=Path(args.log_file),
        )

        if not args.daily_loop:
            break

        sleep_seconds = max(1.0, args.sleep_hours * 3600.0)
        print(f"Cycle {cycle_idx} complete. Sleeping {args.sleep_hours}h...")
        time.sleep(sleep_seconds)
        cycle_idx += 1


if __name__ == "__main__":
    main()

