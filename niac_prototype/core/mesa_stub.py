"""Fallback minimal Mesa-like API for offline execution."""
from __future__ import annotations

from typing import List


class Agent:
    def __init__(self, *args, **kwargs) -> None:
        if len(args) == 1:
            model = args[0]
            unique_id = kwargs.pop("unique_id", None)
        elif len(args) >= 2:
            unique_id, model = args[0], args[1]
        else:
            raise TypeError("Agent requires at least a model argument")
        self.model = model
        self.unique_id = unique_id
        if hasattr(self.model, "register_agent"):
            self.model.register_agent(self)

    def step(self) -> None:  # pragma: no cover - to be overridden
        raise NotImplementedError


class Model:
    def __init__(self) -> None:
        self.running: bool = True
        self._registered_agents: List[Agent] = []
        self.data_registry = {}

    def step(self) -> None:  # pragma: no cover
        raise NotImplementedError

    def register_agent(self, agent: Agent) -> None:
        self._registered_agents.append(agent)

    def deregister_agent(self, agent: Agent) -> None:
        if agent in self._registered_agents:
            self._registered_agents.remove(agent)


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
