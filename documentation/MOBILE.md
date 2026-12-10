# ColorShift Mobile — atelier privé

Première version web installable sur iPhone. Aucun calcul neuronal local sur iOS ; le PC conserve le corpus, les poids, le GPU et les fichiers. Le téléphone sert à superviser et à corriger.

## 1. Sur le PC Windows

- Attendre la sauvegarde du cycle courant, puis arrêter le worker avec `moteur/outils/ARRETER.bat`.
- Exécuter `MISE_A_JOUR.bat`, puis `ENTRAINER.bat` comme d'habitude (conserver l'activation LPIPS/DINO si configurée).
- Lancer `MOBILE.bat` dans une **deuxième fenêtre**. Le serveur ne prend pas le verrou d'entraînement et n'installe aucune dépendance supplémentaire.
- Noter le code privé aléatoire affiché par la console Mobile. Il change à chaque démarrage du serveur. Ne pas l'envoyer sur GitHub ou dans une conversation.
- Test PC : ouvrir `http://127.0.0.1:8765/` et saisir le code.

## 2. Accès distant privé (Tailscale Serve)

Installer Tailscale sur le PC et l'iPhone depuis les canaux officiels ; connecter les deux appareils au même réseau privé (tailnet). Restreindre les membres autorisés à accéder au PC. Ne pas utiliser Funnel, un tunnel Cloudflare public, ni ouvrir un port sur la box.

Dans PowerShell **administrateur**, vérifier que le port HTTPS Tailscale 8443 est libre :

```powershell
tailscale serve status
tailscale serve --bg --https=8443 http://127.0.0.1:8765
```

Autoriser HTTPS/MagicDNS si Tailscale le demande. Vérifier que le résultat indique un service disponible uniquement dans le tailnet. Ouvrir sur l'iPhone l'URL HTTPS exacte affichée, par exemple `https://nom-pc.nom-tailnet.ts.net:8443/` (exemple fictif, ne pas copier). La configuration de Serve persiste, mais le serveur Python Mobile et le worker doivent être relancés après un redémarrage du PC.

Dans Safari : Partager → Sur l'écran d'accueil → Ouvrir comme app web si proposé → Ajouter. Se connecter avec le code de la console. Tester hors du Wi-Fi domestique (4G/5G) avec Tailscale actif. Le serveur est volontairement lié uniquement à 127.0.0.1, pas à l'adresse LAN.

Pour retirer uniquement ce partage, sans réinitialiser les autres services :

```powershell
tailscale serve --https=8443 http://127.0.0.1:8765 off
```

Fermer la console Mobile ou Ctrl+C coupe le service. Le PC doit rester allumé et connecté à Internet. Ne pas faire de publication publique.

## 3. Fonctions

- Suivi des cycles et du batch, pertes, nombre de références, exercices 2K, angles, détails, textures, validation et état de la porte 3D. Actualisation toutes les 10 secondes à l'écran ; un suivi ancien n'est pas assimilé à un apprentissage actif.
- Photos : original réduit et masque, modèle, résolution, provenance, licence ; avis accepté, refusé (motif), annulation. Un refus mobile est ajouté aux exclusions lors du prochain chargement des références. Les fichiers et poids existants sont conservés ; l'annulation ne lève pas les autres exclusions (manuelles, légales ou automatiques). L'approbation est un avis humain, pas un certificat d'identité ou de licence.
- Pilotage : demander une pause à la frontière entre deux cycles, avec les checkpoints du cycle précédent conservés, puis autoriser la reprise. La pause persiste dans un fichier local, y compris si le worker est relancé. En cas de pause réseau déjà en cours, la reprise peut attendre la fin de ce délai. Pas de démarrage à distance d'un worker arrêté, pas de commande shell, pas d'arrêt brutal.
- Galerie : vingt vues effectivement générées par le PC, sélection d'une vue, signalement du défaut, atelier visuel complet (dont diagnostic 3D rotatif si disponible), photo 2K d'exemple et téléchargement GLB si disponible. Les signalements sont liés au hash de la galerie ; une galerie périmée est refusée. Les images signalées sont conservées pour analyse.
- Pas de fonction hors ligne ni d'entraînement neuronal sur iPhone ; les signalements de vues ne modifient pas encore les pertes du modèle. La collecte et l'entraînement restent effectués par le PC.

## 4. Données locales

`local/mobile/reviews/` : un fichier JSON par identifiant Commons ; `local/mobile/feedback/` : motif, numéro de vue, hash de galerie et copie PNG de la vue ; `local/mobile/control.json` : pause demandée. Ces fichiers restent dans local/ non versionné. Aucune écriture directe du journal de collecte ou du fichier de poids.

Le serveur n'expose que les routes prévues, avec un code de session aléatoire, cookie HttpOnly/SameSite Strict/Secure sur HTTPS, contrôle d'origine des écritures, pas de CORS et pas de chemin arbitraire. Tailscale doit rester privé. Ce prototype n'est pas conçu pour un service public multi-utilisateur.

## 5. Vérifications

Depuis la racine :
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s moteur\neural_tests -p test_mobile.py -v
```

Les tests couvrent les routes privées, les refus de requêtes externes, les exclusions réellement lues par le collecteur, les commandes de pause/reprise et les signalements associés à une galerie. Les essais réels iPhone/Windows/Tailscale restent à effectuer.
