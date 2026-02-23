"""Neural NIAC agent using latent vector communication."""
from __future__ import annotations

from typing import Iterable, Optional

from niac_prototype.agents.base_agent import AgentDecision, BaseNIACAgent
from niac_prototype.communication.protocols import MessagePayload
from niac_prototype.communication.aligner import LinearAligner
from niac_prototype.utils.llm_interface import get_embedding


class NeuralAgent(BaseNIACAgent):
    def __init__(
        self,
        unique_id: int,
        model: "NIACModel",
        *,
        latent_dim: int = 128,
        aligner: Optional[LinearAligner] = None,
    ) -> None:
        super().__init__(unique_id, model)
        self.latent_dim = latent_dim
        self.aligner = aligner or LinearAligner(input_dim=latent_dim, output_dim=latent_dim)

    def prepare_message(self, observation: Optional[int]):
        if observation is None:
            return None
        text = f"Je vois le nombre: {observation}"
        embedding = get_embedding(text, dim=self.aligner.input_dim)
        projected = self.aligner.project(embedding)
        self.remember_latent(projected)
        self.model.register_latent(self.unique_id, observation, projected)
        return projected

    def decide(self, observation: Optional[int], inbox: Iterable[MessagePayload]) -> Optional[AgentDecision]:
        numbers = []
        if observation is not None:
            numbers.append(int(observation))
        for message in inbox:
            decoded = self.model.decode_latent(message.content)
            if decoded is not None:
                numbers.append(decoded)
        if len(numbers) == self.model.num_agents:
            return AgentDecision(action="guess", value=sum(numbers))
        return None
