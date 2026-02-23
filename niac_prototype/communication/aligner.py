"""Latent space alignment utilities."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

try:  # NumPy is optional but preferred for alignment fitting
    import numpy as _np
except ImportError:  # pragma: no cover - fallback path
    _np = None


@dataclass
class AlignmentModel:
    matrix: List[List[float]]


class LinearAligner:
    """Linear projection aligner with optional least-squares fitting."""

    def __init__(self, input_dim: int, output_dim: int | None = None) -> None:
        self.input_dim = input_dim
        self.output_dim = output_dim or input_dim
        self._matrix = self._identity_matrix()

    # --- projections -----------------------------------------------------
    def project(self, vector: Sequence[float]) -> List[float]:
        if len(vector) != self.input_dim:
            raise ValueError(f"Expected input dim {self.input_dim}, got {len(vector)}")
        if _np is None:
            # Pure Python matrix multiplication
            return [sum(w * v for w, v in zip(row, vector)) for row in self._matrix]
        arr = _np.asarray(self._matrix)
        vec = _np.asarray(vector)
        return (arr @ vec).astype(float).tolist()

    # --- training --------------------------------------------------------
    def fit(self, pairs: Iterable[Tuple[Sequence[float], Sequence[float]]]) -> None:
        if _np is None:
            return  # cannot train without numpy; keep identity
        sources: list[Sequence[float]] = []
        targets: list[Sequence[float]] = []
        for source, target in pairs:
            sources.append(source)
            targets.append(target)
        if not sources:
            return
        source_mat = _np.asarray(sources)
        target_mat = _np.asarray(targets)
        if source_mat.shape[1] != self.input_dim:
            raise ValueError("Training data input dimension mismatch")
        # Solve target ≈ source @ W^T
        lstsq_res = _np.linalg.lstsq(source_mat, target_mat, rcond=None)
        weights = lstsq_res[0].T  # align shapes to (output_dim, input_dim)
        self._matrix = weights.tolist()
        self.output_dim = weights.shape[0]

    # --- serialization ---------------------------------------------------
    def dump(self) -> AlignmentModel:
        return AlignmentModel(matrix=self._matrix)

    def load(self, model: AlignmentModel) -> None:
        self._matrix = model.matrix
        self.output_dim = len(model.matrix)

    # --- helpers ---------------------------------------------------------
    def _identity_matrix(self) -> List[List[float]]:
        rows = self.output_dim
        cols = self.input_dim
        return [[1.0 if i == j else 0.0 for j in range(cols)] for i in range(rows)]
