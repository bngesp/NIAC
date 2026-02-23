"""Base agent abstractions for NIAC prototype."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence, Union

try:
    from mesa import Agent  # type: ignore
except ImportError:  # pragma: no cover - fallback without Mesa
    from niac_prototype.core.mesa_stub import Agent  # type: ignore

from niac_prototype.communication.protocols import MessagePayload, TextMessage


MessageLike = Union[MessagePayload, Sequence[float], TextMessage, str]


@dataclass
class AgentDecision:
    """Container describing an agent decision/event to be applied in the environment."""

    action: str
    value: Optional[Any] = None


class BaseNIACAgent(Agent):
    """Mesa agent skeleton shared by text and neural variants."""

    def __init__(self, unique_id: int, model: "NIACModel", *, name: Optional[str] = None) -> None:
        try:
            super().__init__(model)
        except TypeError:
            super().__init__(unique_id, model)
        self.unique_id = unique_id
        self.name = name or f"agent-{unique_id}"
        self.last_observation: Optional[Any] = None
        self.last_decision: Optional[AgentDecision] = None
        self.latent_history: list[Any] = []

    # --- lifecycle hooks -------------------------------------------------
    def step(self) -> None:  # Mesa entry-point
        observation = self.observe()
        if observation is not None:
            self.last_observation = observation
            outbound = self.prepare_message(observation)
            if outbound is not None:
                self.emit_message(outbound)
        inbox = self.receive_messages()
        decision = self.decide(observation, inbox)
        if decision is not None:
            self.last_decision = decision
            self.apply_decision(decision)

    # --- override points -------------------------------------------------
    def observe(self) -> Any:
        """Return per-agent observation from the environment."""
        return self.model.environment_view(self)

    def prepare_message(self, observation: Any) -> Optional[MessageLike]:
        """Encode the observation into a transportable message."""
        raise NotImplementedError

    def decide(self, observation: Any, inbox: Iterable[Any]) -> Optional[AgentDecision]:
        """Produce an action/guess from the observation and received messages."""
        raise NotImplementedError

    def apply_decision(self, decision: AgentDecision) -> None:
        """Apply a decision to the environment (default: submit action to model)."""
        self.model.handle_decision(self, decision)

    # --- helpers ---------------------------------------------------------
    def emit_message(self, payload: MessageLike) -> None:
        if isinstance(payload, MessagePayload):
            self.model.channel.broadcast(
                self.unique_id, payload.content, confidence=payload.confidence
            )
        elif isinstance(payload, TextMessage):
            self.model.channel.broadcast_text(self.unique_id, payload.content)
        elif isinstance(payload, str):
            self.model.channel.broadcast_text(self.unique_id, payload)
        else:
            self.model.channel.broadcast(self.unique_id, payload)

    def receive_messages(self) -> Iterable[Any]:
        return self.model.channel.receive(self.unique_id)

    def remember_latent(self, latent: Any) -> None:
        self.latent_history.append(latent)
