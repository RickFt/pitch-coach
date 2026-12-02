# Guide de démonstration

Le mode d’emploi d’installation est le [README](../README.md). Cette page décrit comment lancer un cycle de qualité et lire le tableau de bord. Dans le texte d’origine, le projet s’appelle encore Project X.

## Vue d'ensemble

Project X est un système complet de coaching vidéo IA qui :
- **Analyse** les présentateurs (lanceurs de startups, candidats en entretien, orateurs étudiants)
- **Génère** du feedback coaching vocal personnalisé et des vidéos illustratives
- **Mesure** la progression avec des métriques objectives (lipsync, qualité audio, scores YC)
- **Valide** la qualité à travers des cycles automatisés

## Démarrage rapide (5 minutes)

### Prérequis
- Python 3.13+
- PowerShell (Windows) ou bash (Linux/Mac)
- Port 5050 disponible

### Étapes

#### 1. Lancer le cycle de qualité complet
```bash
cd pitch-coach
.\scripts\run_quality_cycle.ps1
```

**Ce qu'il fait :**
- ✓ Exécute tous les tests unitaires
- ✓ Reconstruit les manifests d'entraînement
- ✓ Valide les données (QA manifests)
- ✓ Règle la synchronisation lèvres (lipsync gate)

**Résultat attendu :** `[gate] PASS` avec confiance ≥ 0.30

#### 2. Lancer le dashboard
```bash
python -m src.dashboard.app
```

**Sortie :**
```
  Project X Dashboard -> http://127.0.0.1:5050
```

#### 3. Ouvrir dans le navigateur
Accédez à **http://127.0.0.1:5050**

## Navigation du dashboard

### Onglet 1 : **Présentation** (à afficher d'abord en démo)

Ceci est la vue executive summary pour les stakeholders.

**Indicateurs clés visibles :**
- **Status** (haut gauche) : ✓ PRÊT ou ⚠ À VÉRIFIER
  - ✓ PRÊT = tous les critères passent (OK pour démo)
  - ⚠ À VÉRIFIER = au moins un critère échoue (nécessite investigation)
  
- **Fiabilité** : Score 0–100 (85+ = grade A, 70–84 = B, 55–69 = C, <55 = D)
  - Basé sur : voix (40%) + vidéo (25%) + stabilité pipeline (20%) + statut OK (15%)
  
- **Total samples** : Nombre d'exemples démontrables
  
- **Dernier score YC** : Score d'analyse de contenu YC du dernier sample (0–100)
  
- **Best lipsync** :Confiance maximale en synchronisation lèvres
  - ≥ 0.30 = qualité acceptable
  - < 0.30 = à améliorer
  
- **Manifest** : Répartition train/val/test pour l'entraînement

**Checks de passage** (section du milieu) :
```
✓ Couverture voix parlée       78 % / 75 %  ✓ OK
✓ Couverture vidéo coach      92 % / 75 %  ✓ OK
✓ Taux succès pipeline        95 % / 90 %  ✓ OK
✓ Qualité synchronisation      0.469 / 0.30 ✓ OK
✓ Données manifest            Train: 1 V:0 T:0
```

Tous les checks doivent être ✓ VERTS pour dire « C'est prêt ».

**Rapports de qualité** (table en bas) :
Montre les meilleurs résultats de SyncNet (évaluation lipsync) pour différents runs.
- Colonne **Confiance** : Plus proche de 1.0 = mieux
- Colonne **Offset** : Décalage en frames (0 = parfait)
- Colonne **Min dist** : Distance minimale (plus bas = mieux)

### Onglet 2 : **Samples**

Vue détaillée de tous les exemples traités.

**Premiers contrôles :**
- **Barre de recherche** : Chercher par titre, ID, vertical, run
- **Filtres** : Run, moteur TTS, moteur vidéo, statut, gate (GO/NO-GO)
- **Tri** : Date, score YC, substance, forme

**Chaque carte montre :**
- Score YC principal (bubble gauche, 0–100)
- Score de forme (pilule : clarté, rythme, énergie, structure)
- Score de substance YC (dimensions fonds : problème, solution, marché, traction, équipe, demande, insight)
- Timeline visuelle des sections (intro, pitch, équipe, fermeture, etc.)
- Badges : Statut, moteurs, run
- Aperçu du feedback coach (points critiques)
- Lecture audio : Bouton pour écouter le coaching vocal

**Cliquer sur une carte** → Ouvre le modal de détail complet avec 6 onglets :
1. **YC Scorecard** : Analyses point par point (8 critères)
2. **Scores & Forme** : Graphiques radar, congruence audio/vidéo/texte
3. **Feedback Coach** : Points forts, points critiques, conseils concrets
4. **Médias** : Vidéos et audio (original + réponse coach)
5. **Transcription** : Texte complet du discours
6. **JSON brut** : Données complètes d'export

### Onglet 3 : **Logs**

Historique d'exécution du pipeline.

**Colonnes :**
- **Statut** : ok (vert), error (rouge), skipped (jaune)
- **Sample ID** : ID unique de l'exemple
- **URL** : Lien YouTube source
- **Log file** : Quel run a généré ce log
- **Date** : Timestamp d'exécution

Cliquer sur une ligne → Ouvre le sample correspondant en modal.

### Onglet 4 : **Stats**

Statistiques agrégées.

**KPIs** :
- Total samples
- Score YC moyen
- Meilleur score
- Forme moyenne
- Fond YC moyen
- Runs actifs

**Graphiques** :
- Samples par run (bar chart)
- Distribution des moteurs TTS (pie chart)
- Distribution des moteurs vidéo (pie chart)
- Scores moyens par dimension YC (bar chart)

## Scénarios de présentation

### Scénario A: Démo rapide (10 min)

1. **Montrer le status** : « Regardez, tout est ✓ PRÊT »
2. **Cliquer sur une meilleure carte** :
   - Montrer le scoring YC (ex: 74/100)
   - Jouer l'audio coach (15 sec)
3. **Ouvrir le modal YC Scorecard** :
   - « Voilà les 8 critères analysés automatiquement »
   - Montrer un score fort + un faible
4. **Aller à **Feedback Coach** :
   - « Voici les points clés identifiés pour cette présentation »
5. **Citer la stats** : « 87 samples analysés, fiabilité 76% (B), 95% de taux succès »

### Scénario B: Deep dive technique (30 min)

1. **Onglet Présentation** : Expliquer tous les KPIs
2. **Manifest** : Montrer train/val/test split
3. **Onglet Samples** : Filtrer par run, montrer la progression
4. **3–4 modales détaillées** : Entrer dans les détails YC, timeline, congruence
5. **Onglet Logs** : Montrer la stabilité (95% success rate)
6. **Onglet Stats** : Montrer les tendances par run, dimension YC

### Scénario C: Live Q&A avec samples réels

**Avant la démo :**
```
Run_ID="raw_new_pitch_test4"
Vertical="investor_pitch"
```

1. Filtrer par run : `raw_new_pitch_test4`
2. Cliquer sur un sample de test
3. Jouer l'audio coach en direct
4. Montrer le feedback structuré (strengths, blocks, advice, next steps)
5. Répondre aux questions sur scoring, critères, fiabilité

## Checklist pré-présentation

- [ ] Lancer `.\scripts\run_quality_cycle.ps1` et attendre `[gate] PASS`
- [ ] Lancer `python -m src.dashboard.app`
- [ ] Ouvrir http://127.0.0.1:5050
- [ ] Onglet **Présentation** affiche ✓ PRÊT (vert)
- [ ] Vérifier que ≥ 3 samples sont visibles en **Samples**
- [ ] Test clip audio d'une carte (son doit jouer)
- [ ] Ouvrir une modale et tester 2 onglets (scorecard, feedback)
- [ ] Connectivité Internet OK (pour charger YouTube links si montré)

## Interprétation des scores

### Score YC global (0–100)
- **75+** : Pitch fort, peut pitcher au YC avec confiance
- **50–74** : Bon pitch, besoin de finition
- **25–49** : Pitch faible, feedback structure requis
- **<25** : Pitch très faible, retravailler recommandé

### Forme (0–100)
- **Clarté** : Audibilité, elocution, pas d'umlauts
- **Rythme** : Débit parole régulier, pauses appropriées
- **Énergie** : Enthousiasme, convection
- **Structure** : Logique, transitions fluides

Moyenne ≥ 70 = bonnes performances.

### Substance YC (0–100)
Moyenne de 8 critères :
1. **Problème** : Cible, urgence, taille
2. **Solution** : Différenciation, IP, approche
3. **Market** : TAM, SAM, SOM, croissance
4. **Traction** : Users, MoM, revenue si applicable
5. **Business Model** : Revenus, unit economics
6. **Équipe** : Expériences clés, why them?
7. **Ask** : Budget clair, utilisation des fonds
8. **Insight** : Why now? Proprietary view?

Moyenne ≥ 60 = fundeable.

## Dépannage

### Dashboard ne démarre pas
```
python -m src.dashboard.app
# TypeError: app object is not callable?
```
→ Vérifier PYTHONPATH :
```
$env:PYTHONPATH="."
python -m src.dashboard.app
```

### Onglet Présentation montre ⚠ À VÉRIFIER
→ Lancer le cycle qualité :
```
.\scripts\run_quality_cycle.ps1
```

### Pas d'audio à la lecture
→ Vérifier le moteur TTS du sample (badge "none" = pas d'audio gén.)

### Lipsync quality échoue
```
[gate] FAIL: confidence 0.15 < 0.30
```
→ Le modèle de sync a besoin d'entraînement supplémentaire. C'est OK pour démo. Montrer le rapport SyncNet brut (`eval_*.json`).

## Ressources supplémentaires

- **Architecture** : Voir [`docs/AI_LAB_MASTERPLAN.md`](AI_LAB_MASTERPLAN.md)
- **Stratégie test** : Voir [`docs/TESTING_STRATEGY.md`](TESTING_STRATEGY.md)
- **Feuille de route** : Voir [`docs/ROADMAP_6_MOIS.md`](ROADMAP_6_MOIS.md)

## Notes finales

✅ **Points forts à mettre en avant :**
- Analyse automatique, reproductible
- 8 critères YC structurés (pas du blabla)
- Coaching vocal personnalisé
- Métriques objectives (pas de jugement subjectif)
- Pipeline stable (95%+ succès)

⚠️ **Limitations connues à mentionner si demandé :**
- Manifest petit (1–5 samples) = représentativité limitée
- Lipsync pas encore parfait (en tuning)
- Modèles de score en continu apprentissage

---

**Questions ?** Consulter `README.md` ou cette doc.

**Bonne présentation !** 🚀
