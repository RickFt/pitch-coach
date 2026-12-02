# Pitch Coach

[![Tests](https://github.com/RickFt/pitch-coach/actions/workflows/tests.yml/badge.svg)](https://github.com/RickFt/pitch-coach/actions/workflows/tests.yml)

Moteur open source pour relire un oral.

Il regarde le fond et la forme : problème, solution, marché, demande, ton, débit, structure. Le premier usage est le pitch investisseur. Le code est prévu pour être repris dans un autre produit.

Documentation in French. The internal name in part of the code is still Project X.

## Lancer

Python 3.11 ou plus récent.

```bash
python -m venv .venv
```

Windows :

```powershell
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python -m src.dashboard.app
```

macOS et Linux :

```bash
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python -m src.dashboard.app
```

Le tableau de bord écoute sur [http://127.0.0.1:5050](http://127.0.0.1:5050).

## Configuration

`.env` reste sur ta machine. `.env.example` ne contient que des exemples.

Pour une session réelle :

- une clé OpenAI, pour la transcription, le retour écrit et la voix
- un projet Supabase, pour les comptes et l’historique. Le schéma est [`supabase.sql`](supabase.sql)

Sans ces deux clés, le serveur peut démarrer, mais le coaching et les comptes ne répondent pas.

## Reprendre le moteur

Le paquet `pitch_coach` n’a aucune dépendance. Un autre projet l’importe sans lancer le site :

```bash
pip install -e .
```

```python
from pitch_coach import PitchContext, extract_live_signals, get_weights

signals = extract_live_signals("Euh, peut-être que le marché est grand.", "standard")
weights = get_weights(PitchContext(target="investor").target)
```

Les notes restent entre 0 et 100. Un jury inconnu retombe sur la grille investisseur. Les poids de chaque grille somment à 1.

## Carte du dépôt

| Chemin | Rôle |
| --- | --- |
| [`src/domain`](src/domain) | Rubriques, score, session. Python pur |
| [`src/evaluation`](src/evaluation) | Moteur d’évaluation par verticale |
| [`src/av_model`](src/av_model) | Modèle audio et vidéo, config d’entraînement |
| [`src/dashboard`](src/dashboard) | Application web et API |
| [`docs`](docs/README.md) | Architecture, développement, tests |
| [`tests`](tests) | Tests |

Le détail du découpage est dans [docs/architecture.md](docs/architecture.md).

## Tests

La suite publique ne demande ni clé, ni GPU, ni modèle :

```bash
python -m pytest tests/test_domain_layer.py tests/test_engine_contract.py tests/test_cloud_storage.py tests/test_training_config.py tests/test_manifests.py tests/test_quality_gate.py tests/test_external_code_safety_scan.py tests/test_external_knowledge_intake.py tests/test_coach_live_summary.py tests/test_evaluate_lipsync.py -q
```

GitHub Actions lance cette suite sur chaque push et chaque pull request. La procédure est dans [CONTRIBUTING.md](CONTRIBUTING.md).

## Ce qui n’est pas dans le dépôt

Les données d’entraînement, les checkpoints et les poids restent locaux (`data/`, `models/`, `checkpoints/`). Les clés aussi.

Wav2Lip et SadTalker ne sont pas inclus. Installe-les à part seulement si tu génères la vidéo du coach.

Les journaux de construction sont rangés dans [docs/notes](docs/notes/README.md). Ce n’est pas le mode d’emploi.

## Participer

- [Contribuer](CONTRIBUTING.md)
- [Code de conduite](CODE_OF_CONDUCT.md)
- [Signaler une faille](SECURITY.md)
- [Changelog](CHANGELOG.md)

## Licence

[MIT](LICENSE).
