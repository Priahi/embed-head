"""Public embedding products whose licences are recorded for reports.

The package does not download these datasets. The strings below follow the
publishers' own notices and should be checked against the file you actually use.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceInfo:
    """Licence record for one public embedding product."""

    name: str
    licence: str
    attribution: str
    url: str
    typical_dim: int
    notes: str


KNOWN_SOURCES: dict[str, SourceInfo] = {
    "tessera": SourceInfo(
        name="tessera",
        licence="CC0-1.0",
        attribution=(
            "Tessera embeddings are published under CC0-1.0. "
            "The authors request attribution even though the licence does not require it."
        ),
        url="https://github.com/ucam-eo/tessera",
        typical_dim=128,
        notes=(
            "Annual 128-channel embeddings from Sentinel-1 and Sentinel-2, "
            "as described by the Tessera project. Confirm the licence on the "
            "version you downloaded before redistributing the vectors. "
            "Embeddings from different Tessera versions are different feature spaces."
        ),
    ),
    "clay": SourceInfo(
        name="clay",
        licence="CC-BY or ODC-BY",
        attribution=(
            "Clay embeddings are published by the Clay Foundation. "
            "v1.5 class-token embeddings are 1024-dimensional. "
            "NAIP catalogs on Source Cooperative are marked CC-BY. "
            "Training-data embeddings are marked ODC-BY. "
            "Use the notice on the file you loaded."
        ),
        url="https://clay-foundation.github.io/model/",
        typical_dim=1024,
        notes=(
            "Chip catalogs are often GeoParquet with a geometry column and "
            "an embeddings list of length 1024. GeoTIFF chips are not read."
        ),
    ),
    "alphaearth": SourceInfo(
        name="alphaearth",
        licence="CC-BY-4.0",
        attribution=(
            "The AlphaEarth Foundations Satellite Embedding dataset is produced "
            "by Google and Google DeepMind."
        ),
        url=(
            "https://developers.google.com/earth-engine/datasets/catalog/"
            "GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL"
        ),
        typical_dim=64,
        notes=(
            "Annual 64-dimensional Satellite Embedding layers. "
            "CC-BY-4.0 requires the attribution sentence above."
        ),
    ),
}


def lookup_source(name: str | None) -> SourceInfo | None:
    """Return a known source record, or ``None`` when the name is not on file."""
    if name is None:
        return None
    return KNOWN_SOURCES.get(name.strip().lower())
