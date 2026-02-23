# Module `communication`

Ce module encapsule la couche de transport entre agents :

- `neural_channel.py` : bus de diffusion in-memory qui gère les rounds, l'historique des messages vectoriels et textuels, et fournit des méthodes de broadcast/receive pour chaque agent.
- `protocols.py` : définitions des structures de message (`MessagePayload` pour les vecteurs, `TextMessage` pour la baseline) et un helper d'inbox.
- `aligner.py` : alignement linéaire optionnel des espaces latents. Par défaut, la projection est l'identité, mais il est possible d'ajuster la matrice via un fit least-squares (si NumPy est disponible).

L'objectif est de permettre la comparaison directe entre un canal texte hérité et un canal neuronal optimisé.
