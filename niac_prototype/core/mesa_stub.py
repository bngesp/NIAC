"""Fallback minimal Mesa-like API for offline execution."""
from __future__ import annotations

from typing import List


class Agent:
    def __init__(self, unique_id: int, model: "Model") -> None:
        self.unique_id = unique_id
        self.model = model

    def step(self) -> None:  # pragma: no cover - to be overridden
        raise NotImplementedError


class Model:
    def __init__(self) -> None:
        self.running: bool = True

    def step(self) -> None:  # pragma: no cover
        raise NotImplementedError


class BaseScheduler:
    def __init__(self, model: Model) -> None:
        self.model = model
        self._agents: List[Agent] = []

    def add(self, agent: Agent) -> None:
        self._agents.append(agent)

    def step(self) -> None:
        for agent in list(self._agents):
            agent.step()


# Mesa fournit plusieurs variantes d'activation; pour le stub, RandomActivation
# est simplement un alias de BaseScheduler.
RandomActivation = BaseScheduler
