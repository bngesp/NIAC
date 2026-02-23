"""Mesa environment for the NIAC number-sum task."""
from __future__ import annotations

import logging
import math
import random
from typing import Dict, Iterable, List, Optional, Tuple

try:
    from mesa import Model  # type: ignore
    from mesa.time import RandomActivation  # type: ignore
    _USING_MESA_STUB = False
except ImportError:  # pragma: no cover - fallback without Mesa
    from niac_prototype.core.mesa_stub import Model, RandomActivation  # type: ignore
    _USING_MESA_STUB = True

from niac_prototype.agents.base_agent import AgentDecision, BaseNIACAgent
from niac_prototype.agents.neural_agent import NeuralAgent
from niac_prototype.agents.text_agent import TextAgent
from niac_prototype.communication.neural_channel import NeuralChannel

logger = logging.getLogger(__name__)


class NumberGameModel(Model):
    def __init__(
        self,
        *,
        num_agents: int = 3,
        mode: str = "neural",
        latent_dim: int = 128,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.num_agents = num_agents
        self.random = random.Random(seed)
        self.channel = NeuralChannel(dim_latent=latent_dim)
        self.schedule = RandomActivation(self)
        self.mode = mode
        self.latent_registry: List[Tuple[List[float], int]] = []
        self.current_numbers: List[int] = []
        self.current_guesses: Dict[int, int] = {}
        self.episode_over: bool = False
        logger.info(
            "Initialisation NumberGameModel mode=%s agents=%d latent_dim=%d stub=%s",
            self.mode,
            self.num_agents,
            latent_dim,
            _USING_MESA_STUB,
        )
        self._init_agents()
        self.reset_episode()

    # --- agent setup -----------------------------------------------------
    def _init_agents(self) -> None:
        for agent_id in range(self.num_agents):
            if self.mode == "text":
                agent = TextAgent(agent_id, self)
            else:
                agent = NeuralAgent(agent_id, self)
            self.schedule.add(agent)
            self.channel.register_agent(agent_id)

    # --- episode lifecycle -----------------------------------------------
    def reset_episode(self) -> None:
        self.current_numbers = [self.random.randint(1, 9) for _ in range(self.num_agents)]
        self.current_guesses.clear()
        self.latent_registry.clear()
        self.episode_over = False
        self.channel.reset()
        logger.debug("Nouvelle épisode: numbers=%s mode=%s", self.current_numbers, self.mode)

    def step(self) -> None:
        if self.episode_over:
            return
        self.schedule.step()
        self.channel.next_round()
        if len(self.current_guesses) == self.num_agents:
            self.episode_over = True

    # --- environment hooks -----------------------------------------------
    def environment_view(self, agent: BaseNIACAgent) -> Optional[int]:
        if self.episode_over:
            return None
        return self.current_numbers[agent.unique_id]

    def handle_decision(self, agent: BaseNIACAgent, decision: AgentDecision) -> None:
        if decision.action == "guess" and decision.value is not None:
            self.current_guesses[agent.unique_id] = int(decision.value)
            logger.info(
                "Agent %s propose %s (mode=%s)", agent.unique_id, decision.value, self.mode
            )

    # --- latent registry --------------------------------------------------
    def register_latent(self, agent_id: int, number: int, latent: Iterable[float]) -> None:
        self.latent_registry.append((list(latent), int(number)))

    def decode_latent(self, latent: Iterable[float]) -> Optional[int]:
        if not self.latent_registry:
            return None
        latent_list = list(latent)
        best_value: Optional[int] = None
        best_distance = float("inf")
        for stored, value in self.latent_registry:
            dist = euclidean_distance(latent_list, stored)
            if dist < best_distance:
                best_distance = dist
                best_value = value
        return best_value

    def true_sum(self) -> int:
        return sum(self.current_numbers)


def euclidean_distance(a: List[float], b: List[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
