"""Metrics helpers for NIAC prototype."""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean
from typing import Dict, Iterable, List


@dataclass
class EpisodeMetrics:
    episode_id: int
    success: bool
    text_tokens: int
    latent_messages: int
    latency_seconds: float
    notes: Dict[str, float] = field(default_factory=dict)


class MetricsSink:
    """Small utility to aggregate metrics across episodes."""

    def __init__(self) -> None:
        self._episodes: List[EpisodeMetrics] = []

    def log_episode(self, record: EpisodeMetrics) -> None:
        self._episodes.append(record)

    def summary(self) -> Dict[str, float]:
        if not self._episodes:
            return {}
        success_rate = sum(1 for ep in self._episodes if ep.success) / len(self._episodes)
        text_avg = mean(ep.text_tokens for ep in self._episodes)
        latent_avg = mean(ep.latent_messages for ep in self._episodes)
        latency_avg = mean(ep.latency_seconds for ep in self._episodes)
        return {
            "episodes": len(self._episodes),
            "success_rate": success_rate,
            "avg_text_tokens": text_avg,
            "avg_latent_messages": latent_avg,
            "avg_latency_seconds": latency_avg,
        }

    def episodes(self) -> Iterable[EpisodeMetrics]:
        return list(self._episodes)
