# AI Lab Masterplan (100% indépendant, sans API)

## 1) Vision du projet
Project X est une plateforme de coaching d'oral orientée pitch investisseur, qui boucle en continu :

- Analyse du fond business (rubric 8 dimensions, style YC-like).
- Analyse non-verbale selon capteurs disponibles.
- Coaching adaptatif tour par tour.
- Mesure de progression intra-session et inter-sessions.
- Feedback final actionnable, explicable et traçable.

Etat avril 2026 : la stack est désormais local-first opérationnelle (ASR local, LLM local, TTS local, lipsync local avec fallback contrôlé).

---

## 2) Théorie du système (niveau recherche)

### 2.1 Problème formel
Evaluation multimodale séquentielle :

- Entrée : séquence de tours (audio obligatoire, vidéo optionnelle).
- Sortie : scores dimensionnels, signaux non-verbaux, diagnostics, recommandations.

Chaque tour met à jour un état de session pour :
- choisir la prochaine intervention de coaching,
- estimer la trajectoire de compétence (progression, stagnation, régression).

### 2.2 Sous-problèmes
- A : ASR robuste fr/en avec sélection moteur et fallback.
- B : scoring sémantique business sur 8 dimensions.
- C : extraction non-verbale primaire + proxy fallback.
- D : agrégation temporelle (trend, variance, cohérence).
- E : explicabilité/auditabilité (preuves, diagnostics, artefacts).

### 2.3 Modèles de score
$$
S_{rubric}=\frac{\sum_d w_d \cdot s_d}{\sum_d w_d}
$$

$$
S_{vertical}=0.40 \cdot S_{form}+0.60 \cdot S_{substance}
$$

$$
R=0.40\cdot C_{spoken}+0.25\cdot C_{video}+0.20\cdot S_{recent}+0.15\cdot S_{ok}
$$

### 2.4 Cohérence temporelle
Suivi longitudinal par dimension via :
- moyenne,
- écart-type,
- coefficient de variation,
- grade de stabilité A/B/C/D.

Le système mesure une stabilité de compétence, pas seulement un score instantané.

### 2.5 Explicabilité
Sorties explicables :
- diagnostics hiérarchisés (info, warning, error),
- explications dimensionnelles,
- evidence textuelles,
- signaux non-verbaux exploitables.

---

## 3) Architecture technique (niveau ingénierie)

### 3.1 Backend
- API Flask orchestrant sessions, scoring, diagnostics, calibration et outcomes.
- Moteur centré état de session + événements.

### 3.2 Briques IA
- ASR local : Whisper/Faster-Whisper.
- LLM local : Ollama (Llama 3.1 8B) en chemin principal.
- TTS local : Piper en chemin principal, Edge en fallback séquentiel.
- Lipsync : Wav2Lip prioritaire si dispo, fallback vidéo stable sinon.
- Aucune dépendance obligatoire à un LLM cloud.

### 3.3 Runtime et résilience
- Registre de santé des intégrations.
- Détection explicite des dégradations.
- Mode dégradé explicite au lieu d'échec silencieux.

### 3.4 Données et persistance
- Sessions en mémoire pour latence.
- Artefacts JSON/JSONL pour traçabilité.
- SQLite pour agrégations, outcomes et corrélations score/outcome.

---

## 4) Etat fonctionnel actuel (avril 2026)

### 4.1 Flux coach
1. Start session.
2. Ingestion audio/vidéo.
3. Transcription avec garde qualité.
4. Scoring verbal + non-verbal.
5. Rebond adaptatif.
6. Mise à jour live des métriques.
7. Feedback structuré final.

### 4.2 Progression
- Vue longitudinale par dimension.
- Séparation coach-ready vs training-only.
- Moins de faux signaux de moyenne globale.

### 4.3 Live
- Briques de signalisation en place.
- Capture périodique client intégrée.
- Full-duplex temps réel encore en industrialisation.

### 4.4 Training/calibration
- Collecte massive active (échelle 1k-10k).
- Auto-label outcomes en place.
- Suivi des cohortes accepted/rejected/unlabeled.
- Mesure du calibration gap en continu.
- Support fr/en renforcé.

### 4.5 Delta technique récent important
- Piper principal stabilisé.
- Edge TTS forcé en mode séquentiel hors pool.
- Wav2Lip validé en exécution locale avec fallback robuste.
- Backfill feedback complété sur le dataset courant (couverture feedback rétablie).

---

## 5) Qualité, sécurité, reproductibilité

### 5.1 Qualité
- Tests pipeline/API disponibles.
- Observabilité opérationnelle active.
- Rescore global possible après évolution du rubric.

### 5.2 Fiabilité
- Gating transcript pour éviter les analyses dégradées.
- Fallbacks explicites sur couches critiques.
- Diagnostic accéléré via registry santé.

### 5.3 Reproductibilité
- Artefacts persistés.
- Scoring rule-based déterministe.
- Historisation SQL pour analyses répétables.

---

## 6) Lecture entrepreneuriale

### 6.1 Proposition de valeur
- B2B : incubateurs, écoles, accélérateurs, corporate innovation.
- B2C/pro : coaching mesurable et itératif.

### 6.2 Différenciation
- Multimodal natif.
- Boucle adaptative.
- Explicabilité utilisable par coach et apprenant.
- Instrumentation score interne versus outcome terrain.

### 6.3 KPI prioritaires
- Gain moyen par dimension sur N sessions.
- Réduction des points faibles.
- Taux de complétion.
- Rétention hebdo.
- Corrélation score interne vs outcomes réels.

### 6.4 Monétisation
- SaaS B2B.
- B2B2C via organismes de formation.
- Offre premium individuelle.

---

## 7) Limites actuelles
- Distribution outcomes encore imparfaitement équilibrée selon cohortes.
- Calibration empirique à poursuivre en continu.
- Stack data suffisante au stade actuel, mais à renforcer pour scale.
- Validation business finale dépend de pilotes multi-contextes instrumentés.

---

## 8) Maturité et prochain saut
Project X est au stade prototype avancé vers pré-produit robuste :

- architecture cohérente,
- stack locale exécutable end-to-end,
- API et observabilité solides,
- collecte/calibration actives,
- trajectoire produit claire.

Point clé : le levier principal de valeur n'est plus l'ajout de features isolées, mais la boucle terrain continue (pilotes, outcomes observables, recalibration empirique).
