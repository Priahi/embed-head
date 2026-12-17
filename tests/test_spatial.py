"""Spatial block folds keep test blocks out of training."""

import numpy as np
import pytest

from embed_head.spatial import SpatialBlockSplitter


def _grid(n_side: int = 4, points: int = 3, seed: int = 0) -> np.ndarray:
    generator = np.random.default_rng(seed)
    rows = []
    for i in range(n_side):
        for j in range(n_side):
            local = generator.uniform(0.2, 0.8, size=(points, 2))
            rows.append(local + np.array([i, j]))
    return np.vstack(rows)


def test_folds_partition_rows_and_blocks() -> None:
    coords = _grid()
    splitter = SpatialBlockSplitter(coords, n_splits=4, block_size=1.0)
    folds = splitter.folds()
    covered = np.concatenate([fold.test for fold in folds])
    assert sorted(covered.tolist()) == list(range(len(coords)))
    for fold in folds:
        train_blocks = set(splitter.codes[fold.train].tolist())
        test_blocks = set(splitter.codes[fold.test].tolist())
        assert train_blocks.isdisjoint(test_blocks)
        assert fold.n_removed_by_buffer == 0


def test_buffer_drops_the_near_training_point() -> None:
    # Block edges sit at x=1.3 (origin 0.3, block size 1). Each block keeps a
    # far point and a point within 0.4 of the other block.
    coords = np.array(
        [
            [0.3, 0.0],
            [1.05, 0.0],
            [1.3, 0.0],
            [2.2, 0.0],
        ]
    )
    splitter = SpatialBlockSplitter(coords, n_splits=2, block_size=1.0, buffer=0.4)
    folds = splitter.folds()
    assert [fold.n_removed_by_buffer for fold in folds] == [1, 1]
    by_test = {tuple(fold.test.tolist()): set(fold.train.tolist()) for fold in folds}
    assert by_test[(0, 1)] == {3}
    assert by_test[(2, 3)] == {0}


def test_buffer_can_empty_a_fold() -> None:
    coords = np.array([[0.0, 0.0], [1.0, 0.0]])
    splitter = SpatialBlockSplitter(coords, n_splits=2, block_size=1.0, buffer=5.0)
    with pytest.raises(ValueError, match="no training samples"):
        splitter.folds()


def test_identical_coordinates_and_too_few_blocks() -> None:
    with pytest.raises(ValueError, match="do not vary"):
        SpatialBlockSplitter(np.ones((8, 2)), n_splits=2)
    close = np.array([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0]])
    with pytest.raises(ValueError, match="fewer than"):
        SpatialBlockSplitter(close, n_splits=2, block_size=10.0)


def test_contiguous_folds_are_spatial_chunks() -> None:
    coords = np.array([[0.5, 0.0], [1.5, 0.0], [2.5, 0.0], [3.5, 0.0]])
    splitter = SpatialBlockSplitter(
        coords, n_splits=2, block_size=1.0, assignment="contiguous"
    )
    folds = splitter.folds()
    assert coords[folds[0].test, 0].max() < coords[folds[1].test, 0].min()


def test_explicit_block_ids() -> None:
    coords = np.linspace(0, 5, 6).reshape(-1, 1)
    coords = np.column_stack([coords, np.zeros(6)])
    blocks = np.array(["a", "a", "b", "b", "c", "c"])
    splitter = SpatialBlockSplitter(coords, block_ids=blocks, n_splits=3, buffer=0.0)
    seen = []
    for fold in splitter.folds():
        seen.append(frozenset(blocks[fold.test].tolist()))
        assert set(blocks[fold.train].tolist()).isdisjoint(blocks[fold.test].tolist())
    assert seen == [frozenset(label) for label in ("a", "b", "c")]
