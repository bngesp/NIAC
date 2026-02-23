"""Common message structures for NIAC prototype communication layers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence


@dataclass
class MessagePayload:
    """Canonical payload shared on the neural channel."""

    sender_id: int
    content: Sequence[float]
    round_index: int
    confidence: Optional[float] = None


@dataclass
class TextMessage:
    """Text baseline payload routed on the comparison channel."""

    sender_id: int
    content: str
    round_index: int


class MessageInbox:
    """Helper to accumulate messages by round and type."""

    def __init__(self) -> None:
        self._items: list[MessagePayload] = []

    def push(self, message: MessagePayload) -> None:
        self._items.append(message)

    def latest(self) -> Optional[MessagePayload]:
        return self._items[-1] if self._items else None

    def __iter__(self) -> Iterable[MessagePayload]:
        return iter(self._items)

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self._items)
