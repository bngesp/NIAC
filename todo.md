Contexte du projet
Je développe un prototype de Neural Inter-Agent Communication (NIAC) où des agents LLM communiquent via des vecteurs latents plutôt que du texte. Je veux créer une simulation simple en local pour valider le concept.

📋 Objectifs de la simulation
Simuler N agents (2-3 pour commencer) qui collaborent sur une tâche simple

Chaque agent utilise un petit modèle LLM local (via Ollama)

Les agents communiquent via un canal neuronal (vecteurs) au lieu de texte

Comparer avec une baseline "texte" pour mesurer les gains

🛠 Stack technique souhaitée
Framework de simulation : Mesa (ou SimPy si plus simple)

LLMs locaux : Ollama avec des modèles légers (tinyllama, phi3, etc.)

Traitement vectoriel : sentence-transformers pour encoder/décoder

Visualisation : Matplotlib/Streamlit basique

🧪 Tâche de test proposée
Le jeu des 3 nombres :

Environnement génère 3 nombres aléatoires

Chaque agent en voit un seul (observation partielle)

Objectif : déterminer collaborativement la somme totale

Communication limitée (max 2 tours)

📦 Structure du code à générer
text
niac_prototype/
├── agents/
│   ├── base_agent.py        # Agent Mesa avec capacités NIAC
│   ├── text_agent.py        # Agent baseline (communication texte)
│   └── neural_agent.py      # Agent NIAC (communication vectorielle)
├── communication/
│   ├── neural_channel.py    # Gestionnaire de bus neuronal
│   ├── aligner.py           # Alignement des espaces latents (simple projection)
│   └── protocols.py         # Formats de message
├── environment/
│   └── number_game.py       # Environnement Mesa
├── utils/
│   ├── llm_interface.py     # Wrapper Ollama
│   └── metrics.py           # Métriques de performance
├── config.yaml              # Configuration
└── run_simulation.py        # Point d'entrée
🔧 Fonctionnalités spécifiques à implémenter
1. Interface Ollama
python
# Fonctions à créer
def query_llm(prompt: str, model="tinyllama") -> str
def get_embedding(text: str) -> List[float]
2. NeuralChannel
python
class NeuralChannel:
    def __init__(self, dim_latent=128):
        self.messages = {}  # stockage temporaire
        self.dim = dim_latent
    
    def broadcast(self, sender_id, latent_vector):
        # Diffuse à tous les autres agents
    
    def receive(self, agent_id):
        # Récupère les messages pour un agent
3. NeuralAgent
python
class NeuralAgent(mesa.Agent):
    def __init__(self, unique_id, model):
        super().__init__(unique_id, model)
        self.latent_space = []  # historique des représentations
        self.projection_layer = None  # à apprendre
        
    def encode_observation(self, obs):
        # Obs -> texte -> embedding -> projection
        text = f"Je vois le nombre: {obs}"
        emb = get_embedding(text)
        # Projeter vers espace commun
        return self.project(emb)
    
    def decode_message(self, latent):
        # Vecteur -> texte approximatif (optionnel)
        # Ou directement intégrer dans le contexte
4. Aligner simple
Pour la première version, utiliser une projection linéaire apprise :

Collecter des paires (texte_A, texte_B) décrivant la même information

Apprendre une matrice W qui aligne les embeddings

📊 Métriques à collecter
Efficacité : Nombre de messages/tokens échangés

Performance : Taux de succès à la tâche

Latence : Temps de communication

Compressibilité : Dimension du vecteur vs longueur texte

🚀 Première version simplifiée
Pour accélérer, on peut commencer avec :

2 agents seulement

Modèle unique pour tous (tinyllama)

Projection identité (pas d'alignement si même modèle)

Tâche : deviner un nombre caché (communication 1 tour)

📝 Livrable attendu
Un dépôt GitHub fonctionnel avec :

Code Python commenté

README détaillé (installation, utilisation)

Scripts de démonstration

Résultats de benchmark préliminaires

⚠️ Contraintes
Tout doit tourner en local (pas d'API externe)

Utiliser des modèles < 3GB (tinyllama, phi3-mini)

Code modulaire et extensible

Agent, peux-tu générer le code complet pour ce prototype, en expliquant tes choix d'implémentation et en proposant des tests simples pour valider le concept NIAC ?