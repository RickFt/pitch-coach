# Développement

## Environnement

Python 3.11 ou plus récent.

```bash
python -m venv .venv
```

Windows :

```powershell
.venv\Scripts\activate
pip install -r requirements-dev.txt
copy .env.example .env
```

macOS et Linux :

```bash
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
```

`requirements-dev.txt` installe les dépendances de l’application et pytest.

## Tests qui gardent le dépôt

Ces tests ne téléchargent rien et n’ont pas besoin de clé :

```bash
python -m pytest tests/test_domain_layer.py tests/test_engine_contract.py tests/test_cloud_storage.py tests/test_training_config.py tests/test_manifests.py tests/test_quality_gate.py tests/test_external_code_safety_scan.py tests/test_external_knowledge_intake.py tests/test_coach_live_summary.py tests/test_evaluate_lipsync.py -q
```

C’est la suite lancée par GitHub Actions à chaque push et à chaque pull request. Elle couvre le domaine, les manifests, la config d’entraînement et des contrôles de fichiers.

Les autres tests dans `tests/` touchent l’application, la vidéo ou des bibliothèques lourdes. Lance-les en local quand tu modifies ces zones.

## Lancer l’application

```bash
python -m src.dashboard.app
```

Le tableau de bord écoute sur le port 5050, ou sur le port suivant s’il est pris.

## Ce qui ne se commit pas

- `.env` et toute clé réelle
- `data/`, `models/`, `checkpoints/`, `results/`
- un environnement virtuel
- le dossier `NEOMA_Venture_LAB/`

## Style

Le domaine reste sans framework. Une fonction nouvelle qui note un oral va dans `src/domain` ou `src/evaluation`, pas dans une route Flask. Les routes appellent le domaine, elles ne recalculent pas le score.
