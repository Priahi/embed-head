"""In-memory table of frozen embeddings."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class EmbeddingTable:
    """Embeddings aligned with optional labels, coordinates, and block ids.

    ``coords`` are ``(x, y)`` or ``(lon, lat)`` in the file's own units.
    Spatial blocks treat those units as Euclidean. They are not reprojected.
    """

    X: np.ndarray
    y: np.ndarray | None = None
    coords: np.ndarray | None = None
    ids: np.ndarray | None = None
    blocks: np.ndarray | None = None
    source: str | None = None
    feature_names: list[str] | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.X = np.asarray(self.X, dtype=np.float64)
        if self.X.ndim != 2 or self.X.shape[1] == 0:
            raise ValueError(
                f"embeddings must have shape (n_samples, n_features), got {self.X.shape}"
            )
        if not np.isfinite(self.X).all():
            raise ValueError("embeddings contain NaN or infinite values")
        n = self.X.shape[0]
        if n == 0:
            raise ValueError("embedding table has no rows")
        if self.y is not None:
            self.y = np.asarray(self.y)
            if self.y.ndim != 1 or len(self.y) != n:
                raise ValueError(f"labels must have shape ({n},), got {self.y.shape}")
        if self.coords is not None:
            self.coords = np.asarray(self.coords, dtype=np.float64)
            if self.coords.shape != (n, 2):
                raise ValueError(
                    f"coords must have shape ({n}, 2), got {self.coords.shape}"
                )
            if not np.isfinite(self.coords).all():
                raise ValueError("coordinates contain NaN or infinite values")
        if self.ids is not None:
            self.ids = np.asarray(self.ids)
            if len(self.ids) != n:
                raise ValueError(f"ids must have length {n}, got {len(self.ids)}")
        if self.blocks is not None:
            self.blocks = np.asarray(self.blocks)
            if len(self.blocks) != n:
                raise ValueError(f"block ids must have length {n}, got {len(self.blocks)}")
        if self.feature_names is not None:
            self.feature_names = [str(name) for name in self.feature_names]
            if len(self.feature_names) != self.X.shape[1]:
                raise ValueError(
                    "feature_names length does not match the embedding width"
                )

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    def labeled_mask(self) -> np.ndarray:
        """True where a label is present."""
        if self.y is None:
            return np.zeros(self.n_samples, dtype=bool)
        y = self.y
        if np.issubdtype(y.dtype, np.floating):
            return np.isfinite(y)
        if y.dtype == object:
            mask = np.ones(len(y), dtype=bool)
            for i, value in enumerate(y.tolist()):
                if _missing_label(value):
                    mask[i] = False
            return mask
        return np.ones(len(y), dtype=bool)

    def subset(self, mask: np.ndarray) -> EmbeddingTable:
        """Return a copy of the rows where ``mask`` is true."""
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.n_samples,):
            raise ValueError(
                f"mask must have shape ({self.n_samples},), got {mask.shape}"
            )
        if not mask.any():
            raise ValueError("mask selected no rows")
        return EmbeddingTable(
            X=self.X[mask],
            y=None if self.y is None else self.y[mask],
            coords=None if self.coords is None else self.coords[mask],
            ids=None if self.ids is None else self.ids[mask],
            blocks=None if self.blocks is None else self.blocks[mask],
            source=self.source,
            feature_names=None if self.feature_names is None else list(self.feature_names),
            metadata=dict(self.metadata),
        )


def _missing_label(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and not math.isfinite(value):
        return True
    if isinstance(value, np.floating) and not np.isfinite(value):
        return True
    return False


def infer_task(y: np.ndarray) -> str:
    """Guess classification or regression from the label values.

    Integer and nearly-integer labels with at most 20 distinct values are
    treated as classes. Pass ``task`` explicitly when that guess is wrong,
    for example integer-valued counts.
    """
    labels = np.asarray(y)
    if labels.dtype == object or labels.dtype.kind in {"U", "S", "O"}:
        return "classification"
    if np.issubdtype(labels.dtype, np.bool_):
        return "classification"
    if np.issubdtype(labels.dtype, np.integer):
        return "classification" if np.unique(labels).size <= 20 else "regression"
    if np.issubdtype(labels.dtype, np.floating):
        finite = labels[np.isfinite(labels)]
        if finite.size == 0:
            raise ValueError("labels are all missing")
        unique = np.unique(np.round(finite.astype(np.float64), decimals=8))
        if unique.size <= 20 and np.all(np.isclose(finite, np.round(finite))):
            return "classification"
        return "regression"
    raise ValueError(f"cannot infer a task from label dtype {labels.dtype}")
