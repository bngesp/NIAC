# NIAC Prototype Overview

Ce dépôt contient un prototype de communication neuronale entre agents IA (NIAC). Il orchestre une simulation Mesa où des agents LLM coopèrent pour résoudre le jeu des trois nombres, en comparant deux modes de communication : texte et vecteurs latents. Les principaux composants sont :

- `niac_prototype/` : package Python regroupant les agents, le canal de communication neuronal, l'environnement Mesa et les utilitaires.
- `run_simulation.py` : point d'entrée CLI qui exécute la simulation pour différents modes et agrège les métriques.
- `config.yaml` : paramètres par défaut (nombre d'agents, épisodes, dimension des vecteurs, etc.).
- `tests/` : tests de fumée assurant le bon fonctionnement du canal de communication et de l'environnement.

Le flux principal :
1. L'environnement génère trois nombres et distribue une observation partielle à chaque agent.
2. Les agents émettent soit des messages texte, soit des vecteurs latents via le `NeuralChannel`.
3. Après un nombre limité de tours, chaque agent soumet une estimation de la somme totale.
4. Le runner compare la performance et les coûts de communication des deux modes, puis produit une synthèse de métriques.

Pour plus de détails sur chaque module, consulte les fichiers `README.md` présents dans les sous-répertoires.
