# Changelog

Le format suit [Keep a Changelog](https://keepachangelog.com/fr/1.1.0/). Le projet est en `0.x` : l’API peut encore bouger.

## [0.1.1] - 2026-12-02

- Le moteur s’importe via `pitch_coach`, sans Flask ni base.
- Les notes restent bornées entre 0 et 100.
- Les marqueurs français accentués (`peut-être`, `voilà`) sont reconnus.
- L’intégration continue tourne sur Python 3.11 et 3.12, avec Ruff sur le domaine.

## [0.1.0] - 2026-12-02

Première publication.

- Moteur de score d’un oral sur huit dimensions de fond, plus les signaux de forme.
- Session de coaching : ouverture, tours, bilan, progression.
- Tableau de bord Flask et schéma Supabase.
- Suite de tests légère, lancée en intégration continue.
- Les données d’entraînement, les poids et les clés restent hors du dépôt.
