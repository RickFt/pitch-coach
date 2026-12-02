# Pitch Coach

Moteur open source pour relire un oral.

Il regarde le fond et la forme : problème, solution, marché, demande, ton, débit, structure. Le premier usage est le pitch investisseur. Le code est prévu pour être repris dans un autre produit.

Dans le code et dans quelques écrans, le nom interne est encore **Project X**. Le dépôt public, lui, s’appelle Pitch Coach.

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

Pour une session réelle, il faut :

- une clé OpenAI, pour la transcription, le retour écrit et la voix
- un projet Supabase, pour les comptes et l’historique. Le schéma est dans `supabase.sql`

Sans ces deux clés, le serveur peut démarrer, mais le coaching et les comptes ne répondent pas.

## Ce qui est dans le dépôt

| Dossier | Rôle |
| --- | --- |
| `src/domain` | Rubriques, score, session de coaching |
| `src/av_model` | Modèle audio et vidéo |
| `src/evaluation` | Moteur d’évaluation |
| `src/dashboard` | Application web et API |
| `configs` | Entraînement |
| `scripts` | Données, qualité, entraînement |
| `tests` | Tests |

## Ce qui n’y est pas

Les données d’entraînement, les checkpoints et les poids restent locaux (`data/`, `models/`, `checkpoints/`). Les clés aussi.

Wav2Lip et SadTalker ne sont pas inclus. Installe-les à part seulement si tu génères la vidéo du coach.

Les notes dans `docs/` viennent du travail de construction. Elles décrivent la direction du moteur, pas un mode d’emploi figé.

## Licence

[MIT](LICENSE).
