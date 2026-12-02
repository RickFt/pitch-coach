# Architecture

Pitch Coach sépare le jugement d’un oral, le modèle audio-vidéo, et l’application web. Le nom interne dans une partie du code reste Project X.

```mermaid
flowchart LR
  subgraph app [Application]
    Dashboard[Tableau de bord Flask]
    API[API de session]
  end
  subgraph coeur [Coeur]
    Domain[Domaine]
    Scoring[Score et relance]
    Eval[Evaluation]
  end
  subgraph modele [Modele]
    AV[Modele audio-video]
    Configs[Configs d'entrainement]
  end
  Dashboard --> API
  API --> Domain
  API --> Scoring
  Eval --> Domain
  Configs --> AV
```

## Point d’entrée stable

Un autre projet importe `pitch_coach`. Ce paquet réexporte le domaine et n’entraîne ni Flask, ni Supabase, ni modèle. Le site reste dans `src.dashboard`.

## Domaine

`src/domain` est du Python pur. Pas de Flask, pas de base, pas d’appel à un modèle.

Une session de pitch a un contexte : public visé, objectif, stade, secteur, langue, durée. Le fond est noté sur huit dimensions :

- problem
- solution
- market
- traction
- business_model
- team
- ask
- unique_insight

Chaque dimension a un poids et un minimum. `src/domain/scoring.py` transforme une transcription en signaux de parole (débit, mots de remplissage, hésitations) et en relance du coach : accusé, question suivante, points manquants.

Les verticales prévues pour les données sont `investor_pitch`, `job_interview`, `student_oral`, `recrutement`, `sales_training` et `presentation`.

## Évaluation

`src/evaluation` porte un moteur de score par verticale : clarté, structure, débit, confiance, timing. Il peut tourner sans l’interface web. L’entraînement du modèle audio-vidéo est un autre chemin, dans `src/av_model`.

## Application

`src/dashboard` est une application Flask avec Socket.IO. Les parcours sont des blueprints : coach, authentification, administration, institution, instructeur.

Une session vivante passe par :

| Méthode | Chemin | Rôle |
| --- | --- | --- |
| POST | `/api/coach/sessions` | Ouvre une session |
| POST | `/api/coach/sessions/<id>/turn` | Envoie un tour de parole |
| GET | `/api/coach/sessions/<id>/summary` | Lit le bilan |
| POST | `/api/coach/sessions/<id>/finalize` | Clôt la session |
| GET | `/api/coach/users/<user_id>/progress` | Suit la progression |

Le direct ajoute la signalisation WebRTC, des images pour la posture, et un état de jury. Ces routes vivent dans le même blueprint.

Les comptes et l’historique passent par Supabase. Le schéma est `supabase.sql`. Les fichiers média peuvent rester locaux ou partir sur S3.

## Ce qui reste dehors

Les poids, les checkpoints et les corpus ne sont pas dans le dépôt. Wav2Lip et SadTalker non plus : ce sont des outils de génération vidéo, branchés seulement si tu les installes à côté.
