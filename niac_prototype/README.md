# Package `niac_prototype`

Ce package regroupe les briques nécessaires à la simulation NIAC :

- `agents/` : implémentations Mesa pour les variantes texte et neuronale.
- `communication/` : canal de diffusion, protocoles et alignement des vecteurs.
- `environment/` : modèle Mesa du "jeu des trois nombres".
- `utils/` : auxiliaires d'intégration LLM (Ollama/sentence-transformers) et agrégation de métriques.
- `core/` : stub Mesa minimal activé automatiquement si la dépendance officielle est absente.

Les modules sont conçus pour être modulaires afin de tester différentes stratégies de communication inter-agents. Chaque répertoire détaille ses responsabilités dans son propre `README.md`.
