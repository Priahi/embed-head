"""Deterministic offline embeddings for tests and the README demo.

The labels follow a smooth spatial field, and the embedding matrix is that
field plus isotropic noise. A linear probe can recover the field. Nothing
here is a real place or a real satellite product.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from embed_head.io import write_embeddings
from embed_head.schema import EmbeddingTable


def make_table(
    *,
    n: int = 400,
    d: int = 16,
    task: str = "classification",
    seed: int = 0,
    extent: float = 1000.0,
    source: str = "synthetic",
    n_classes: int = 2,
    noise: float = 0.35,
    flip: float = 0.05,
) -> EmbeddingTable:
    """Build a labeled embedding table on a regular grid."""
    if n < 16:
        raise ValueError("n must be at least 16")
    if d < 2:
        raise ValueError("d must be at least 2")
    if task not in {"classification", "regression"}:
        raise ValueError("task must be classification or regression")
    if task == "classification" and n_classes < 2:
        raise ValueError("n_classes must be at least 2")

    generator = np.random.default_rng(seed)
    side = int(np.ceil(np.sqrt(n)))
    axis = (np.arange(side) + 0.5) * (extent / side)
    xx, yy = np.meshgrid(axis, axis, indexing="xy")
    coords = np.column_stack([xx.ravel(), yy.ravel()])[:n]
    unit = coords / extent
    field = np.sin(2 * np.pi * unit[:, 0]) + np.cos(2 * np.pi * unit[:, 1])
    direction = generator.normal(size=d)
    direction /= np.linalg.norm(direction)
    embeddings = 1.5 * field[:, None] * direction[None, :]
    embeddings += noise * generator.normal(size=(n, d))

    if task == "classification":
        if n_classes == 2:
            labels: np.ndarray = (field > 0).astype(np.int64)
            labels[generator.random(n) < flip] ^= 1
        else:
            edges = np.quantile(field, np.linspace(0.0, 1.0, n_classes + 1)[1:-1])
            labels = np.digitize(field, edges).astype(np.int64)
    else:
        labels = field + generator.normal(scale=0.1, size=n)

    return EmbeddingTable(
        X=embeddings,
        y=labels,
        coords=coords,
        ids=np.arange(n),
        source=source,
        metadata={"synthetic": True, "seed": seed, "task": task},
    )


def write_fixture(
    path: str | Path,
    *,
    geometry: bool = False,
    n: int = 400,
    d: int = 16,
    task: str = "classification",
    seed: int = 0,
    extent: float = 1000.0,
    source: str = "synthetic",
    n_classes: int = 2,
    noise: float = 0.35,
    flip: float = 0.05,
) -> EmbeddingTable:
    """Write :func:`make_table` to Parquet, GeoParquet, CSV, or npz."""
    table = make_table(
        n=n,
        d=d,
        task=task,
        seed=seed,
        extent=extent,
        source=source,
        n_classes=n_classes,
        noise=noise,
        flip=flip,
    )
    file = Path(path)
    write_embeddings(table, file, geometry=geometry or file.suffix.lower() == ".geoparquet")
    return table
