"""Probe heads for frozen Earth observation embeddings."""

from embed_head._version import __version__
from embed_head.io import load_embeddings, write_embeddings
from embed_head.probe import (
    FitResult,
    Prediction,
    ProbeModel,
    evaluate,
    fit_probe,
    load_model,
    predict,
    save_model,
)
from embed_head.schema import EmbeddingTable
from embed_head.sources import KNOWN_SOURCES, SourceInfo
from embed_head.spatial import SpatialBlockSplitter

__all__ = [
    "EmbeddingTable",
    "FitResult",
    "KNOWN_SOURCES",
    "Prediction",
    "ProbeModel",
    "SourceInfo",
    "SpatialBlockSplitter",
    "__version__",
    "evaluate",
    "fit_probe",
    "load_embeddings",
    "load_model",
    "predict",
    "save_model",
    "write_embeddings",
]
