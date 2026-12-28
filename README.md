# Pitch Vision

Application web pour analyser un **extrait de match de football** : on charge une vidéo, on calibre le terrain en cliquant quelques repères, et on obtient :

- une **vidéo tableau de bord** (image annotée + carte tactique 2D + statistiques),
- les **positions de chaque joueur et du ballon** image par image (`positions.csv`, en mètres),
- des **statistiques estimées** (`stats.json`) : possession, passes, duels, pertes de balle, distance et vitesse par joueur.

> **À lire avant d'interpréter les chiffres.** Ce sont des estimations par vision par ordinateur sur un extrait court.
> La possession, les passes et les duels reposent sur une heuristique de proximité du ballon, pas sur des annotations d'événements.
> Les identifiants de joueurs peuvent changer après une occultation ou une coupe. Le ballon est petit et souvent mal détecté.

## Comment ça marche

```
vidéo ──► détection (joueurs, ballon) ──► suivi des joueurs ──► équipes (couleur des maillots)
              │                                   │
              └──► mouvement de caméra (flux optique, joueurs masqués)
                                  │
   calibration manuelle (4+ repères sur la 1re image) ──► homographie image → terrain (mètres)
                                  │
                      positions terrain ──► statistiques ──► vidéo tableau de bord + CSV + JSON
```

- **Calibration** : vous cliquez des repères connus (coins, rond central, surfaces…) sur la première image. Le bouton « Vérifier la calibration » reprojette les lignes du terrain sur l'image : elles doivent se superposer aux vraies lignes.
- **Caméra panoramique** (type Veo) : le mouvement de caméra est estimé image par image et chaîné à la calibration. Sur un extrait court (10 à 60 s) c'est suffisant ; une dérive est possible sur de longs mouvements. Cochez « Caméra fixe » si elle ne bouge pas.
- **Équipes** : clustering des couleurs de maillot (2 équipes + un groupe « autres » pour arbitre et gardiens).

## Version 2 : suivi plus prudent, ligne de commande, vue 3D

- **Suivi prudent** : deux associations presque aussi plausibles (croisement de joueurs) ferment les fragments au lieu de deviner ; un trou vaut mieux qu'un échange d'identité. `fragments.csv` liste les fragments (durée, nombre d'observations, confiance moyenne) pour la relecture humaine.
- **Ballon** : sélection de la trajectoire la plus plausible par programmation dynamique, avec un état « absent ». Les statistiques n'utilisent que les observations ; les trous courts ne sont interpolés que pour l'affichage (`observed = 0` dans le CSV).
- **Tuiles** (`--tiles 2|3`) : détection par morceaux d'image pour les petits objets (plus lent).
- **Reprise** (`--cache dossier`) : les détections sont mises en cache par blocs ; une analyse interrompue reprend sans refaire la détection.
- **Échelle inconnue** (`--unknown-scale`) : aucune distance ni vitesse n'est fournie.
- **Sorties** : `positions.csv` (`frame,time_s,track_id,role,x_m,y_m,observed,confidence`), `fragments.csv`, `stats.json`, `calibration.json`, `scene3d.json` (à charger dans la visionneuse 3D), `dashboard.mp4`.

### Séquences à plusieurs plans et angles de caméra

Une séquence télé enchaîne des plans (large, gros plan, autre caméra). Le pipeline :
1. **découpe en plans** (coupes de couleurs/pixels + sauts de cadrage d'une même caméra) ;
2. **écarte les plans inexploitables** (gros plans, peu de pelouse, trop peu de joueurs) et le dit dans `stats.json > shots` ;
3. **calibre chaque plan** : repères cliqués (`anchors`, un jeu par plan ou par angle ; au sein d'un plan, plusieurs jeux limitent la dérive, le plus proche dans le temps est utilisé) ;
4. **recale seul** un plan sans repères sur un plan déjà calibré (correspondance de points SIFT), uniquement s'il vient de la même caméra et si le résultat est géométriquement plausible. Sinon le plan est **écarté et signalé** plutôt que deviné ;
5. suit, mesure et compte **plan par plan** (suivi remis à zéro à chaque coupe, identifiants uniques) puis fusionne.

Limites : un plan pris depuis une autre position (derrière le but, caméra aérienne) exige ses propres repères ; la même personne n'est pas reconnue d'un plan à l'autre (les identifiants repartent) ; les gros plans ne sont pas analysés (pieds coupés, échelle variable).

### Ligne de commande

    python -m app.cli video.mp4 --calib calibration.json --out sortie --start 12 --seconds 10 --stride 2 --cache cache --no-render

`calibration.json` : `{"anchors": [{"at_s": 2.5, "points": [{"px": 312, "py": 357, "x": 0, "y": 30.34}, ...]}]}` (pixels de l'image à l'instant `at_s`, mètres sur le terrain ; un jeu par plan/angle). Forme courte : `{"points": [...]}` pour la première image analysée. L'interface web ne gère pour l'instant qu'un seul jeu de repères. Au moins 4 repères bien répartis (non alignés) ; un plan de diffusion qui bouge exige une calibration soignée (environ 8 repères).

### Limites connues
Plan de diffusion : la caméra bouge et coupe, la dérive du mouvement de caméra reste de quelques pixels. Les positions dans une mêlée sont bruitées. Un ballon en l'air est projeté au sol. L'identité des joueurs n'est jamais déduite de la vidéo.

## Lancer

### Option 1 : GitHub Codespaces (aucune installation)
Sur la page du dépôt : **Code → Codespaces → Create codespace**. L'environnement s'installe seul ; lancez ensuite :

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Le port 8000 s'ouvre dans le navigateur. Codespaces n'a pas de GPU : prévoyez plusieurs minutes pour 30 secondes de vidéo (voir *Performances*).

### Option 2 : en local

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # sans GPU ; sinon omettez cette ligne
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Ouvrez http://localhost:8000. Les poids du modèle (`yolov8m.pt`) sont téléchargés au premier lancement.

### Option 3 : Docker

```bash
docker build -t pitch-vision .
docker run -p 8000:8000 -v "$PWD/data:/data" pitch-vision
```

## Performances

| Matériel | Ordre de grandeur (modèle `yolov8m`, 1280 px) |
|---|---|
| GPU NVIDIA récent | temps réel ou mieux |
| CPU 4 cœurs | environ 1 à 2 s par image analysée |

Sur CPU, réduisez le coût : `PITCH_VISION_WEIGHTS=yolov8s.pt` (plus rapide), « Une image sur 2 » ou 3 dans l'interface, et une durée max courte.

## Variables d'environnement

| Variable | Défaut | Rôle |
|---|---|---|
| `PITCH_VISION_DATA` | `data` | dossier de stockage des vidéos et résultats |
| `PITCH_VISION_WEIGHTS` | `yolov8m.pt` | poids du détecteur (chemin ou nom Ultralytics) |
| `PITCH_VISION_MAX_MB` | `500` | taille max d'une vidéo |

## Améliorer la précision

- **Entraînez un détecteur sur vos images** (joueurs, ballon, gardiens, arbitre) : c'est le gain le plus important, surtout pour le ballon.
  Le détecteur est interchangeable : toute classe respectant `Detector` dans `app/pipeline.py` convient.
- **Calibration automatique** : aujourd'hui manuelle. Un modèle de détection de points clés du terrain pourrait la remplacer.
- **Événements** : un vrai comptage de passes et de duels demande un modèle d'événements ou des annotations.

## Structure

```
app/
  main.py        API FastAPI (upload, calibration, traitement en arrière-plan, résultats)
  pipeline.py    détection, suivi, mouvement de caméra, équipes, orchestration
  tracker.py     suivi multi-objets minimal (IoU + vitesse constante)
  pitch.py       géométrie du terrain, repères, homographie
  stats.py       possession, passes, duels, distances
  render.py      vidéo tableau de bord
  static/        interface web (une seule page)
tests/           tests sur une scène synthétique (aucun modèle requis)
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Les tests utilisent une scène synthétique avec une caméra qui panote et un détecteur factice : ils vérifient la calibration, le suivi du mouvement de caméra, les statistiques et le flux complet de l'API sans télécharger de modèle.

## Licences et droits

- Le code de ce dépôt est fourni tel quel ; choisissez la licence qui vous convient avant de le publier.
- Le détecteur par défaut, **Ultralytics YOLO, est sous licence AGPL-3.0** : à prendre en compte si vous proposez ce service à des tiers (ou utilisez un autre détecteur).
- Vous êtes responsable des droits sur les vidéos que vous traitez (images de matchs, droits à l'image des joueurs, en particulier des mineurs).
- Idée de départ : le projet open source [pitch-replay](https://github.com/Sujar-Henry/pitch-replay) (MIT). Ce dépôt est une implémentation indépendante.
