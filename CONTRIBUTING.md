# Contribuer

Le projet est open source sous licence MIT. Une contribution utile est petite, testée, et explique le comportement qu’elle change.

## Avant de coder

Ouvre une issue si le changement touche le score, l’API ou le format des données. Pour une typo ou un test manquant, une pull request suffit.

## Préparer la branche

1. Fork le dépôt, ou crée une branche si tu as déjà l’accès.
2. Parte de `main`.
3. Installe l’environnement décrit dans [docs/development.md](docs/development.md).

## Vérifier

Lance la suite légère avant d’ouvrir la pull request :

```bash
python -m pytest tests/test_domain_layer.py tests/test_engine_contract.py tests/test_cloud_storage.py tests/test_training_config.py tests/test_manifests.py tests/test_quality_gate.py tests/test_external_code_safety_scan.py tests/test_external_knowledge_intake.py tests/test_coach_live_summary.py tests/test_evaluate_lipsync.py -q
```

Si tu modifies le tableau de bord ou l’évaluation, lance aussi les tests du fichier concerné.

## La pull request

- Un sujet par pull request.
- Décris le comportement avant et après.
- N’ajoute pas de clé, de corpus, ni de poids de modèle.
- Le domaine reste indépendant de Flask et de Supabase.

## Code de conduite

Le [code de conduite](CODE_OF_CONDUCT.md) s’applique aux issues, aux pull requests et aux discussions.
