# Open Source Map (inspiration technique)

## Multimodal AV
- VATT (google-research): Transformer AVT, pré-entraînement multimodal, heads de projection croisée.
- AV-HuBERT (facebookresearch): masquage multimodal et prétexte de prédiction sur unités discrètes, très utile pour robustesse audio+vidéo.

## Self-supervised vision
- MAE (facebookresearch/mae): principe de masquage fort (ex: 75%) + reconstruction des patches.
- VideoMAE (papier): extension vidéo du principe MAE avec redondance temporelle.

## Vidéo engineering
- Video Swin Transformer: bonnes pratiques de sampling, pipelines data et réglages d’entraînement.
- MMAction2: catalogue d’architectures vidéo, pipelines de lecture, scheduling et validation.

## Systèmes distribués
- PyTorch DDP natif
- Accelerate (option simplification)
- DeepSpeed ZeRO (si montée en taille modèle)

## Leçons à reprendre dans ce repo
1. Pré-entraînement SSL avant supervision
2. Masquage fort en vidéo, masquage modéré en audio
3. Pertes multi-objectifs pondérées
4. LR scaling avec batch effectif
5. Checkpoints fréquents + métriques séparées par vertical
