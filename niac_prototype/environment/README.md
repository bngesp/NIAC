# Module `environment`

- `number_game.py` implémente `NumberGameModel`, une extension de Mesa `Model` représentant le jeu des trois nombres.
- L'environnement distribue un nombre différent à chaque agent, gère le canal de communication et collecte les guesses.
- Il expose des hooks (`environment_view`, `handle_decision`) consommés par les agents et maintient un registre de latents pour décoder approximativement les messages neuronaux.
- Des utilitaires comme `euclidean_distance` facilitent la reconstruction des observations à partir des vecteurs.

Ce module constitue la scène commune sur laquelle les différentes stratégies de communication peuvent être comparées.
