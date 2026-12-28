# Pitch Vision 3D (version test)

Visionneuse 3D statique (Three.js) d'une séquence de football analysée par vision par ordinateur.
Données d'exemple : `data/but.json` (corner court, positions en mètres, ballon estimé).

## Voir en local
    python3 -m http.server 8000   # puis http://localhost:8000

## Format des données
`players[]` : `{id, team, t[], x[], y[]}` — x = mètres depuis la ligne de but, y = latéral (0 = côté drapeau).
`ball[]` : `{t, x, y, obs}` — `obs=false` : position interpolée. `events[]` : légendes `[t, texte]`.

## Limites
Positions estimées ; ballon aérien projeté au sol ; joueurs sans hauteur mesurée.
Three.js (MIT) est inclus dans `vendor/`.
