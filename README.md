# ColorShift V4 — IA Photo et IA 3D

**2 ou 4 photos → références gratuites complémentaires → 20 vues → reconstruction 3D locale.**

Prototype expérimental avec modèles propres. La qualité et la disponibilité des véhicules ne sont pas garanties.

## Démarrage Windows

1. INSTALLATION.bat (uniquement si nécessaire), puis MISE_A_JOUR.bat.
2. CARIMAGES.bat : import de l'index gratuit.
3. PREPARER_3DREALCAR.bat : préparation des scans conservés ; ou AJOUTER_DONNEES.bat pour un modèle 3D autorisé.
4. ENTRAINER.bat : apprentissage réel des deux IA.
5. DEMARRER.bat : test de génération.

Ne pas relancer le nettoyage destructif des scans déjà nettoyés. Les poids et données locales restent intacts. ARRETER.bat interrompt le worker ; DIAGNOSTIC_3DREALCAR.bat lit les erreurs locales ; [suivi agrégé](https://github.com/ColorShift-FR/colorshift-3d-pipeline/issues/6).

- [Pipeline actif, commandes et limites](GENERATION.md)
- [Installation Windows](WINDOWS.md)
- [Sources et droits](REFERENCES.md)
- [Banc de qualification historique BMW](BMW.md), [moteur multi-véhicules](VEHICULES.md), [rapport](RAPPORT_FINAL.md)

Les scripts de qualification historique restent nécessaires aux tests et aux imports. Les données, sources, poids, résultats et journaux locaux ne doivent jamais être publiés. Aucun moteur génératif externe.
