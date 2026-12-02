# Pitch Coach

Moteur open source pour analyser un oral : le fond, le ton, le débit et la structure. La première verticale est le pitch investisseur. Le même moteur peut servir à d’autres projets.

## Démarrage

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python -m src.dashboard.app
```

Le tableau de bord écoute sur `http://127.0.0.1:5050`.

Renseigne `.env` en local. Ce fichier n’est pas versionné. `.env.example` ne contient que des valeurs d’exemple.

## Ce que contient ce dépôt

- `src/` : modèle audio et vidéo, domaine du coach, évaluation, tableau de bord
- `configs/` : configuration d’entraînement
- `scripts/` : préparation des données et entraînement
- `tests/` : tests
- `supabase.sql` : schéma de base

Les données d’entraînement, les checkpoints et les poids de modèles restent en dehors du dépôt (`data/`, `models/`, `checkpoints/`).

La génération vidéo peut s’appuyer sur Wav2Lip ou SadTalker. Ces projets ne sont pas inclus : installe-les à part si tu en as besoin.

## Licence

MIT. Voir [LICENSE](LICENSE).
