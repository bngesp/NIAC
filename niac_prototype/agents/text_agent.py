"""Text baseline agent for comparison."""
from __future__ import annotations

from typing import Iterable, Optional

from niac_prototype.agents.base_agent import AgentDecision, BaseNIACAgent
from niac_prototype.communication.protocols import TextMessage


class TextAgent(BaseNIACAgent):
    def prepare_message(self, observation: Optional[int]) -> Optional[str]:
        if observation is None:
            return None
        return f"Je vois le nombre: {observation}"

    def receive_messages(self) -> Iterable[TextMessage]:
        return self.model.channel.receive_text(self.unique_id)

    def decide(self, observation: Optional[int], inbox: Iterable[TextMessage]) -> Optional[AgentDecision]:
        numbers = []
        if observation is not None:
            numbers.append(int(observation))
        for message in inbox:
            parsed = self._parse_number(message.content)
            if parsed is not None:
                numbers.append(parsed)
        if len(numbers) == self.model.num_agents:
            return AgentDecision(action="guess", value=sum(numbers))
        return None

    def _parse_number(self, text: str) -> Optional[int]:
        parts = text.split(":")
        if len(parts) != 2:
            return None
        try:
            return int(parts[1].strip())
        except ValueError:
            return None
