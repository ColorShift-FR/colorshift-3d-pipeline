# ColorShift V4 — IA Photo et IA 3D

**2 ou 4 photos → références gratuites complémentaires → 20 vues → reconstruction 3D locale.**

Prototype expérimental avec modèles propres. La qualité et la disponibilité des véhicules ne sont pas garanties.

## Démarrage Windows

1. INSTALLATION.bat (uniquement si nécessaire), puis MISE_A_JOUR.bat.
2. CARIMAGES.bat : import de l'index gratuit (facultatif si déjà importé).
3. ENTRAINER.bat : collecte aléatoire et apprentissage autonome, sans dépendance 3DRealCar.
4. ARRETER.bat : arrêter l'apprentissage avant le test.
5. DEMARRER.bat : test de génération avec la paire conservée.

La géométrie 3D réelle est facultative. Le mode autonome s'appuie sur des photos réelles faiblement supervisées et un prior procédural original ; les sorties restent expérimentales.

Ne pas relancer le nettoyage destructif des scans déjà nettoyés. Les poids et données locales restent intacts. ARRETER.bat interrompt le worker ; DIAGNOSTIC_3DREALCAR.bat lit les erreurs locales ; [suivi agrégé](https://github.com/ColorShift-FR/colorshift-3d-pipeline/issues/6).

- [Pipeline actif, commandes et limites](GENERATION.md)
- [Installation Windows](WINDOWS.md)
- [Sources et droits](REFERENCES.md)
- [Banc de qualification historique BMW](BMW.md), [moteur multi-véhicules](VEHICULES.md), [rapport](RAPPORT_FINAL.md)

Les scripts de qualification historique restent nécessaires aux tests et aux imports. Les données, sources, poids, résultats et journaux locaux ne doivent jamais être publiés. Aucun moteur génératif externe.
