# Dossier `tests`

Ce dossier contient des tests de fumée pour le prototype NIAC :

- `test_channel.py` vérifie que le `NeuralChannel` diffuse correctement les vecteurs et que l'émetteur ne reçoit pas son propre message.
- `test_number_game.py` (désactivé si Mesa n'est pas installé) exécute une simulation courte en modes texte et neural pour confirmer qu'au moins un agent trouve la somme correcte.

Les tests utilisent PyTest et peuvent servir de point de départ pour des scénarios plus poussés (benchmarks automatisés, tests d'alignement, etc.).
