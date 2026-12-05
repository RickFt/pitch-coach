from src.domain.grounded_rebound import build_grounded_rebound, extract_metrics


def test_extract_metrics_finds_percent_and_currency():
    text = "On a 120 pilotes et 18% de conversion, pour un MRR de 12k€."
    metrics = extract_metrics(text)
    assert any("120" in m for m in metrics)
    assert any("%" in m or "18" in m for m in metrics)


def test_rebound_quotes_claim_and_avoids_generic_thanks():
    transcript = (
        "Notre solution aide les entreprises. On a déjà 120 pilotes dans 3 pays "
        "et ça marche plutôt bien, beaucoup de gens sont intéressés."
    )
    dims = {
        "problem": 40, "solution": 55, "market": 35, "traction": 58,
        "business_model": 30, "team": 45, "ask": 25, "unique_insight": 40,
    }
    rebound = build_grounded_rebound(transcript, dimensions=dims, language="fr")
    assert "120" in rebound.ack or "pilotes" in rebound.ack.lower()
    assert "Merci, j'ai bien noté ton point." not in rebound.ack
    assert rebound.next_question
    assert "jalons précis sur 18 mois" not in rebound.next_question.lower()
    assert rebound.critique
    assert rebound.target_dimension in dims


def test_rebound_probes_metric_when_present():
    transcript = (
        "Aujourd'hui on a 40 clients payants et un NRR de 115%. "
        "La croissance vient surtout du bouche-à-oreille."
    )
    dims = {
        "problem": 50, "solution": 50, "market": 48, "traction": 70,
        "business_model": 42, "team": 50, "ask": 40, "unique_insight": 45,
    }
    rebound = build_grounded_rebound(
        transcript,
        dimensions=dims,
        asked_dimensions=["ask"],
        language="fr",
    )
    assert rebound.metrics
    joined = f"{rebound.critique} {rebound.next_question}".lower()
    assert any(token in joined for token in ("payant", "actif", "30", "cac", "payback", "prix", "chiffre"))


def test_short_evasive_answer_gets_sharp_pushback():
    rebound = build_grounded_rebound(
        "Ouais on a beaucoup de traction bientôt.",
        dimensions={"traction": 20, "ask": 10, "market": 15},
        language="fr",
    )
    assert "court" in rebound.ack.lower() or "esquive" in rebound.critique.lower() or "vague" in rebound.critique.lower()
    assert rebound.next_question
