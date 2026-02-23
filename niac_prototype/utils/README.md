# Module `utils`

- `llm_interface.py` fournit une interface unifiée vers Ollama et les embeddings `sentence-transformers`, avec un fallback déterministe basé sur un hash pour fonctionner hors-ligne.
- `metrics.py` définit `EpisodeMetrics` et `MetricsSink` pour enregistrer et synthétiser les mesures de performance (taux de succès, volume de messages, latence).

Ces utilitaires isolent les dépendances externes (LLM locaux) et standardisent la collecte des résultats afin de faciliter l'expérimentation.
