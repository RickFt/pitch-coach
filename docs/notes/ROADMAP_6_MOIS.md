# Roadmap 6 mois (focus investor pitch)

## M1 — Données & protocole
- Schéma de labels final (général + investor)
- Pipeline collecte audio/vidéo + consentements
- Outil de contrôle qualité (durée, fps, SR, corruption)

## M2 — SSL multimodal
- Lancer pretrain SSL (script pretrain_ssl.py)
- Stabiliser masques, température InfoNCE, scheduler
- Export checkpoints SSL utilisables en fine-tuning

## M3 — Supervision générale
- Entraîner scores/tags transverses
- Construire baselines unimodales comparatives
- Valider robustesse bruit/lumière

## M4 — Vertical investor_pitch (priorité)
- Fine-tuning tête investor_pitch
- Grille spécifique: persuasion, traction, clarté business
- Évaluation experts + analyse erreurs

## M5 — Optimisation avancée
- Ablations: fusion, losses, batch effectif
- Distillation éventuelle pour modèle plus léger
- Calibration score final et seuils d’alerte

## M6 — Préparation extension
- Congeler backbone stable v1
- Ajouter têtes job_interview / student_oral
- Mise en place benchmark multi-vertical
