# Theory Curriculum (passer au niveau labo)

## Bloc A — Fondations mathématiques (2-3 semaines)
- Algèbre linéaire: projections, SVD, espaces vectoriels
- Probas: variables aléatoires, espérance, entropie, KL
- Optimisation: gradients, Hessienne, conditionnement
- Ressources: Deep Learning Book (chap 2-8), PML Book 1

## Bloc B — Deep Learning moderne (2 semaines)
- Backprop avancée, normalisation, régularisation
- Schedulers, warmup, weight decay découplé (AdamW)
- Calibration et diagnostic des pertes
- Ressources: CS231n (réseaux profonds), notes Distill optimisation

## Bloc C — Transformers & représentation (2 semaines)
- Self-attention, multi-head, positional encoding
- Scaling des Transformers, stabilité entraînement
- Représentation multimodale et espaces partagés
- Ressources: Attention Is All You Need, AST, VATT

## Bloc D — Self-supervised learning (2 semaines)
- Contrastive learning (InfoNCE)
- Masked modeling (MAE/VideoMAE)
- Alignement inter-modale audio-vidéo
- Ressources: Lilian Weng (contrastive), MAE, VideoMAE

## Bloc E — Méthodologie de recherche (continu)
- Hypothèse -> protocole -> ablation -> conclusion
- Contrôle des confounders et reproductibilité
- Journal d’expériences et décisions d’architecture

## Exercices obligatoires
1. Re-dériver InfoNCE et ses gradients principaux
2. Implémenter un mini Transformer from scratch
3. Reproduire une baseline unimodale audio puis vidéo
4. Ajouter une fusion et comparer avec tests statistiques
