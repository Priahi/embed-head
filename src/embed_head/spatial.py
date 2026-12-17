"""Spatial block splits for held-out geographic scores.

Blocks are square grid cells in the coordinate units of the table, or an
explicit block id. Folds hold out whole blocks, so a test point never shares
a block with a training point. A buffer can also drop training points that
sit near the test block. Distance is Euclidean in the same units, not geodesic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import NearestNeighbors

from embed_head._exhaustive import exhaustive


@dataclass(frozen=True)
class FoldSlice:
    """One held-out fold."""

    fold: int
    train: np.ndarray
    test: np.ndarray
    n_removed_by_buffer: int


class SpatialBlockSplitter:
    """Group samples into grid blocks and assign those blocks to folds.

    ``assignment="systematic"`` deals spatially sorted blocks round-robin, so
    each fold still covers the map while every test block is absent from
    training. ``assignment="contiguous"`` gives each fold a chunk of that
    same spatial order.
    """

    def __init__(
        self,
        coords: np.ndarray | None = None,
        block_ids: np.ndarray | None = None,
        *,
        n_splits: int = 5,
        block_size: float | None = None,
        buffer: float = 0.0,
        assignment: str = "systematic",
    ) -> None:
        if coords is None and block_ids is None:
            raise ValueError("spatial blocks need coordinates or a block id column")
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2")
        if buffer < 0:
            raise ValueError("buffer must be >= 0")
        if buffer > 0 and coords is None:
            raise ValueError("a buffer needs coordinates")
        if assignment not in ("systematic", "contiguous"):
            raise ValueError("assignment must be systematic or contiguous")
        if block_ids is not None and block_size is not None:
            raise ValueError("pass either a block id column or block_size, not both")

        self.coords = None if coords is None else _as_coords(coords)
        self.buffer = float(buffer)
        self.n_splits = int(n_splits)
        self.assignment = assignment

        if block_ids is None:
            assert self.coords is not None
            size = (
                float(block_size)
                if block_size is not None
                else choose_block_size(self.coords, n_splits)
            )
            if size <= 0:
                raise ValueError("block_size must be positive")
            self.block_size: float | None = size
            self.codes = block_codes(self.coords, size)
        else:
            ids = np.asarray(block_ids)
            if self.coords is not None and len(ids) != len(self.coords):
                raise ValueError("block ids and coordinates have different lengths")
            _, inverse = np.unique(ids, return_inverse=True)
            self.codes = inverse.astype(np.int64, copy=False)
            self.block_size = None

        n_blocks = int(np.unique(self.codes).size)
        if n_blocks < n_splits:
            raise ValueError(
                f"found {n_blocks} spatial blocks, which is fewer than "
                f"n_splits={n_splits}. Use a smaller block size or fewer folds."
            )
        self.n_blocks = n_blocks
        self.fold_ids = _assign_folds(self.coords, self.codes, n_splits, assignment)

    def get_n_splits(self) -> int:
        return self.n_splits

    def folds(self) -> list[FoldSlice]:
        """Materialise every fold. Test indices partition the rows."""
        slices: list[FoldSlice] = []
        for fold in range(self.n_splits):
            test = np.flatnonzero(self.fold_ids == fold)
            train = np.flatnonzero(self.fold_ids != fold)
            if test.size == 0:
                raise ValueError(f"fold {fold} has no test samples")
            removed = 0
            if self.buffer > 0:
                assert self.coords is not None
                before = int(train.size)
                train = _apply_buffer(self.coords, train, test, self.buffer)
                removed = before - int(train.size)
            if train.size == 0:
                raise ValueError(
                    f"fold {fold} has no training samples after applying the buffer. "
                    "Decrease the buffer or increase the block size."
                )
            slices.append(
                FoldSlice(
                    fold=fold,
                    train=np.sort(train),
                    test=np.sort(test),
                    n_removed_by_buffer=removed,
                )
            )
        return slices


def choose_block_size(coords: np.ndarray, n_splits: int) -> float:
    """Pick a square size that yields at least ``n_splits`` occupied blocks."""
    coords = _as_coords(coords)
    span = coords.max(axis=0) - coords.min(axis=0)
    longest = float(span.max())
    if longest <= 0:
        raise ValueError(
            "coordinates do not vary. Pass a block id column or use a non-spatial split."
        )
    size = longest / float(n_splits)
    for _ in range(24):
        if np.unique(block_codes(coords, size)).size >= n_splits:
            return float(size)
        size *= 0.5
    raise ValueError(
        "could not form enough spatial blocks. Set a block size or reduce n_splits."
    )


def block_codes(coords: np.ndarray, block_size: float) -> np.ndarray:
    """Integer code of the grid cell containing each point."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    coords = _as_coords(coords)
    origin = coords.min(axis=0)
    indices = np.floor((coords - origin) / block_size).astype(np.int64)
    _, inverse = np.unique(indices, axis=0, return_inverse=True)
    return inverse.astype(np.int64, copy=False)


def _assign_folds(
    coords: np.ndarray | None,
    codes: np.ndarray,
    n_splits: int,
    assignment: str,
) -> np.ndarray:
    unique = np.unique(codes)
    if coords is None:
        ordered = unique
    else:
        centroids = np.vstack([coords[codes == block].mean(axis=0) for block in unique])
        order = np.lexsort((centroids[:, 0], centroids[:, 1]))
        ordered = unique[order]
    fold_of = np.empty(len(unique), dtype=np.int64)
    if assignment == "systematic":
        for index, block in enumerate(ordered):
            fold_of[int(block)] = index % n_splits
    elif assignment == "contiguous":
        for fold, chunk in enumerate(np.array_split(ordered, n_splits)):
            for block in chunk:
                fold_of[int(block)] = fold
    else:
        exhaustive(assignment)
    return fold_of[codes]


def _apply_buffer(
    coords: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    buffer: float,
) -> np.ndarray:
    if train.size == 0 or test.size == 0:
        return train
    neighbors = NearestNeighbors(n_neighbors=1, algorithm="kd_tree")
    neighbors.fit(coords[test])
    distances, _ = neighbors.kneighbors(coords[train])
    return train[distances[:, 0] >= buffer]


def _as_coords(coords: np.ndarray) -> np.ndarray:
    array = np.asarray(coords, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"coords must have shape (n_samples, 2), got {array.shape}")
    if len(array) == 0:
        raise ValueError("coords are empty")
    if not np.isfinite(array).all():
        raise ValueError("coordinates contain NaN or infinite values")
    return array
