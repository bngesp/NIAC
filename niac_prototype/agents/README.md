# Module `agents`

Ce module définit les agents Mesa utilisés dans la simulation :

- `base_agent.py` : classe abstraite `BaseNIACAgent` qui gère le cycle d'observation, de communication et de décision, ainsi que la structure `AgentDecision`.
- `text_agent.py` : agent baseline qui encode ses observations en texte naturel, les transmet via le canal texte et reconstitue la somme à partir des messages reçus.
- `neural_agent.py` : agent NIAC qui transforme ses observations en vecteurs latents (via embeddings + projection), mémorise l'historique et tente de décoder les vecteurs entrants pour estimer la somme.

Les agents consomment les services du `NeuralChannel` et de l'environnement pour orchestrer la communication et l'action.
