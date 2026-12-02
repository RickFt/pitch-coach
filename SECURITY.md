# Sécurité

## Versions concernées

La branche `main` est la version publique.

## Signaler un problème

N’ouvre pas d’issue publique pour une faille, une clé exposée, ou un accès non prévu.

Écris à [fingoue.rickywil@hotmail.com](mailto:fingoue.rickywil@hotmail.com) avec :

- le fichier et le comportement concernés
- l’impact que tu vois
- si tu as déjà un moyen de le reproduire, les étapes, sans coller de secret

## Ce que le dépôt ne doit pas contenir

Les clés vivent dans `.env`, jamais dans git. Les enregistrements, checkpoints et exports de base non plus. Si une clé a été poussée par erreur, révoque-la chez le fournisseur, puis signale-le par email.
