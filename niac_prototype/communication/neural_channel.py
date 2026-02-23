"""Neural communication bus abstraction."""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence

from niac_prototype.communication.protocols import MessagePayload, TextMessage


class NeuralChannel:
    """Simple in-memory broadcast channel for latent vectors."""

    def __init__(self, *, dim_latent: int = 128, agent_ids: Optional[Iterable[int]] = None) -> None:
        self.dim = dim_latent
        self.current_round: int = 0
        self._mailboxes: Dict[int, List[MessagePayload]] = defaultdict(list)
        self._text_mailboxes: Dict[int, List[TextMessage]] = defaultdict(list)
        self._neural_history: List[MessagePayload] = []
        self._text_history: List[TextMessage] = []
        if agent_ids:
            for agent_id in agent_ids:
                self.register_agent(agent_id)

    # --- registry --------------------------------------------------------
    def register_agent(self, agent_id: int) -> None:
        self._mailboxes.setdefault(agent_id, [])
        self._text_mailboxes.setdefault(agent_id, [])

    # --- neural traffic --------------------------------------------------
    def broadcast(self, sender_id: int, latent_vector: Sequence[float], *, confidence: Optional[float] = None) -> None:
        payload = MessagePayload(
            sender_id=sender_id,
            content=list(latent_vector),
            round_index=self.current_round,
            confidence=confidence,
        )
        self._neural_history.append(payload)
        for receiver_id in self._mailboxes:
            if receiver_id == sender_id:
                continue
            self._mailboxes[receiver_id].append(payload)

    def receive(self, agent_id: int) -> List[MessagePayload]:
        messages = list(self._mailboxes.get(agent_id, []))
        self._mailboxes[agent_id].clear()
        return messages

    # --- text baseline ---------------------------------------------------
    def broadcast_text(self, sender_id: int, text: str) -> None:
        payload = TextMessage(sender_id=sender_id, content=text, round_index=self.current_round)
        self._text_history.append(payload)
        for receiver_id in self._text_mailboxes:
            if receiver_id == sender_id:
                continue
            self._text_mailboxes[receiver_id].append(payload)

    def receive_text(self, agent_id: int) -> List[TextMessage]:
        messages = list(self._text_mailboxes.get(agent_id, []))
        self._text_mailboxes[agent_id].clear()
        return messages

    # --- lifecycle -------------------------------------------------------
    def next_round(self) -> None:
        self.current_round += 1

    def snapshot(self) -> Dict[str, int]:
        return {
            "neural_messages": len(self._neural_history),
            "text_messages": len(self._text_history),
            "round_index": self.current_round,
        }

    def neural_history(self) -> List[MessagePayload]:
        return list(self._neural_history)

    def text_history(self) -> List[TextMessage]:
        return list(self._text_history)

    def reset(self) -> None:
        for mailbox in self._mailboxes.values():
            mailbox.clear()
        for mailbox in self._text_mailboxes.values():
            mailbox.clear()
        self._neural_history.clear()
        self._text_history.clear()
        self.current_round = 0
