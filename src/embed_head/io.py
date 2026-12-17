"""Load frozen embeddings from Parquet, GeoParquet, CSV, or NumPy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from embed_head.schema import EmbeddingTable
from embed_head.wkb import geojson_xy, pack_point, representative_xy

_TABULAR = {".parquet", ".geoparquet", ".csv"}
_LABEL_CANDIDATES = ("label", "labels", "class", "target")
_ID_CANDIDATES = ("id", "sample_id", "system:index")
_COORD_PAIRS = (
    ("x", "y"),
    ("lon", "lat"),
    ("longitude", "latitude"),
    ("easting", "northing"),
)
_GEOMETRY_CANDIDATES = ("geometry", "geom", "wkb_geometry")
_VECTOR_NAMES = {"embedding", "embeddings", "vector"}


def load_embeddings(
    path: str | Path,
    *,
    embedding_col: str = "embedding",
    embedding_prefix: str | None = None,
    label_col: str | None = None,
    x_col: str | None = None,
    y_col: str | None = None,
    id_col: str | None = None,
    block_col: str | None = None,
    source: str | None = None,
    labels_path: str | Path | None = None,
    embedding_col_explicit: bool = False,
) -> EmbeddingTable:
    """Read a table of frozen embeddings.

    A vector column named ``embedding`` is stacked as-is. Otherwise columns
    named ``emb_0``, ``embedding_0``, or ``A00`` are used in numeric order.
    Coordinates come from a GeoParquet geometry, or from ``x``/``y``,
    ``lon``/``lat``, ``longitude``/``latitude``, or ``easting``/``northing``.
    """
    table = _load_table(
        path,
        embedding_col=embedding_col,
        embedding_prefix=embedding_prefix,
        label_col=label_col,
        x_col=x_col,
        y_col=y_col,
        id_col=id_col,
        block_col=block_col,
        source=source,
        embedding_col_explicit=embedding_col_explicit,
    )
    if labels_path is None:
        return table
    ids, labels, coords = load_label_frame(
        labels_path,
        label_col=label_col,
        id_col=id_col,
        x_col=x_col,
        y_col=y_col,
    )
    return join_labels(table, ids, labels, coords)


def load_label_frame(
    path: str | Path,
    *,
    label_col: str | None = None,
    id_col: str | None = None,
    x_col: str | None = None,
    y_col: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Read ids, labels, and optional coordinates from a table without embeddings."""
    file = _existing(path)
    suffix = file.suffix.lower()
    if suffix == ".npz":
        return _labels_from_npz(file, label_col=label_col, id_col=id_col)
    if suffix not in _TABULAR and suffix not in {".gpkg", ".geojson"}:
        raise ValueError("labels must be Parquet, GeoParquet, CSV, or npz")
    if suffix in {".gpkg", ".geojson"}:
        _reject_direct_vector_gis(suffix)
    frame = _read_frame(file)
    labels, resolved_label = _labels_from_frame(frame, label_col)
    if labels is None or resolved_label is None:
        raise ValueError("labels file has no label column")
    ids = _ids_from_frame(frame, id_col, required=True)
    assert ids is not None
    coords = _coords_from_frame(frame, file, x_col, y_col, reserved={resolved_label})
    return ids, labels, coords


def join_labels(
    table: EmbeddingTable,
    ids: np.ndarray,
    labels: np.ndarray,
    coords: np.ndarray | None = None,
) -> EmbeddingTable:
    """Attach labels by id. Embedding rows must all match. Extra labels are ignored."""
    if table.ids is None:
        raise ValueError("embeddings need an id column to join a labels file")
    embedding_keys = [_key(value) for value in table.ids.tolist()]
    if len(embedding_keys) != len(set(embedding_keys)):
        raise ValueError("duplicate ids in embeddings")
    label_keys = [_key(value) for value in np.asarray(ids).tolist()]
    if len(label_keys) != len(set(label_keys)):
        raise ValueError("duplicate ids in labels")
    lookup = {key: index for index, key in enumerate(label_keys)}
    order: list[int] = []
    missing = 0
    for value in table.ids.tolist():
        key = _key(value)
        found = lookup.get(key)
        if found is None:
            missing += 1
            order.append(-1)
        else:
            order.append(found)
    if missing:
        raise ValueError(f"{missing} embedding rows have no matching label id")
    aligned = np.asarray(labels)[np.asarray(order)]
    joined_coords = table.coords
    if joined_coords is None and coords is not None:
        joined_coords = np.asarray(coords)[np.asarray(order)]
    metadata = dict(table.metadata)
    metadata["labels_joined"] = True
    return EmbeddingTable(
        X=table.X,
        y=aligned,
        coords=joined_coords,
        ids=table.ids,
        blocks=table.blocks,
        source=table.source,
        feature_names=table.feature_names,
        metadata=metadata,
    )


def write_embeddings(table: EmbeddingTable, path: str | Path, *, geometry: bool = False) -> None:
    """Write a table this package can read back."""
    file = Path(path)
    suffix = file.suffix.lower()
    if suffix == ".npz":
        payload: dict[str, np.ndarray] = {"X": np.asarray(table.X)}
        if table.y is not None:
            payload["y"] = np.asarray(table.y)
        if table.coords is not None:
            payload["coords"] = np.asarray(table.coords)
        if table.ids is not None:
            payload["ids"] = np.asarray(table.ids)
        if table.blocks is not None:
            payload["blocks"] = np.asarray(table.blocks)
        if table.source:
            payload["source"] = np.asarray(table.source)
        payload["synthetic"] = np.asarray(bool(table.metadata.get("synthetic", False)))
        _savez(file, payload)
        return
    if suffix == ".csv":
        _write_csv(table, file)
        return
    if suffix in {".parquet", ".geoparquet"}:
        _write_parquet(table, file, geometry=geometry or suffix == ".geoparquet")
        return
    raise ValueError("write embeddings to .parquet, .geoparquet, .csv, or .npz")


def write_predictions(
    path: str | Path,
    *,
    prediction: np.ndarray,
    proba: np.ndarray | None = None,
    classes: np.ndarray | None = None,
    ids: np.ndarray | None = None,
) -> None:
    """Write ``prediction`` and, for classifiers, one probability column per class."""
    file = Path(path)
    frame: dict[str, object] = {}
    if ids is not None:
        frame["id"] = np.asarray(ids)
    frame["prediction"] = np.asarray(prediction)
    if proba is not None and classes is not None:
        matrix = np.asarray(proba)
        for index, label in enumerate(classes.tolist()):
            frame[f"proba_{label}"] = matrix[:, index]
    data = pd.DataFrame(frame)
    suffix = file.suffix.lower()
    if suffix == ".csv":
        data.to_csv(file, index=False)
        return
    if suffix in {".parquet", ".geoparquet"}:
        data.to_parquet(file, index=False)
        return
    if suffix == ".npz":
        payload = {"prediction": np.asarray(prediction)}
        if ids is not None:
            payload["ids"] = np.asarray(ids)
        if proba is not None:
            payload["proba"] = np.asarray(proba)
        if classes is not None:
            payload["classes"] = np.asarray(classes)
        _savez(file, payload)
        return
    raise ValueError("write predictions to .csv, .parquet, or .npz")


def _load_table(
    path: str | Path,
    *,
    embedding_col: str,
    embedding_prefix: str | None,
    label_col: str | None,
    x_col: str | None,
    y_col: str | None,
    id_col: str | None,
    block_col: str | None,
    source: str | None,
    embedding_col_explicit: bool,
) -> EmbeddingTable:
    file = _existing(path)
    suffix = file.suffix.lower()
    if suffix == ".npy":
        matrix = _sample_matrix(_read_array(file), what=file.name)
        return EmbeddingTable(X=matrix, source=source, metadata={"path": str(file)})
    if suffix == ".npz":
        return _from_npz(file, source=source)
    if suffix in {".gpkg", ".geojson"}:
        _reject_direct_vector_gis(suffix)
    if suffix not in _TABULAR:
        raise ValueError(
            "unsupported embedding file. Use .parquet, .geoparquet, .csv, .npy, or .npz"
        )
    frame = _read_frame(file)
    if frame.empty:
        raise ValueError("embedding file has no rows")
    matrix, names = _matrix_from_frame(
        frame,
        embedding_col=embedding_col,
        embedding_prefix=embedding_prefix,
        explicit=embedding_col_explicit,
    )
    labels, resolved_label = _labels_from_frame(frame, label_col)
    reserved = {name for name in (resolved_label, block_col) if name}
    coords = _coords_from_frame(frame, file, x_col, y_col, reserved=reserved)
    ids = _ids_from_frame(frame, id_col, required=False)
    blocks = _column(frame, block_col) if block_col else None
    file_meta = _embed_head_meta(file)
    metadata: dict[str, object] = {"path": str(file), "format": suffix.lstrip(".")}
    if names:
        metadata["embedding_columns"] = list(names)
    if file_meta.get("synthetic") is True:
        metadata["synthetic"] = True
    stored_source = file_meta.get("source")
    resolved_source = source or (stored_source if isinstance(stored_source, str) else None)
    return EmbeddingTable(
        X=matrix,
        y=labels,
        coords=coords,
        ids=ids,
        blocks=None if blocks is None else np.asarray(blocks),
        source=resolved_source,
        feature_names=names,
        metadata=metadata,
    )


def _from_npz(path: Path, *, source: str | None) -> EmbeddingTable:
    data = _read_archive(path)
    try:
        keys = set(data.files)
        matrix_key = _first_key(keys, ("X", "embeddings", "embedding"))
        if matrix_key is None:
            raise ValueError("npz must contain X, embeddings, or embedding")
        label_key = _first_key(keys, ("y", "label", "labels"))
        id_key = _first_key(keys, ("ids", "id"))
        block_key = _first_key(keys, ("blocks", "block", "block_id"))
        matrix = _sample_matrix(np.asarray(data[matrix_key]), what=f"{path.name}:{matrix_key}")
        coords = _coords_from_npz(data, keys)
        stored_source = _npz_text(data, "source")
        labels = None if label_key is None else np.asarray(data[label_key])
        ids = None if id_key is None else np.asarray(data[id_key])
        blocks = None if block_key is None else np.asarray(data[block_key])
        synthetic = "synthetic" in keys and bool(np.asarray(data["synthetic"]).item())
    finally:
        data.close()
    metadata: dict[str, object] = {"path": str(path), "format": "npz"}
    if synthetic:
        metadata["synthetic"] = True
    return EmbeddingTable(
        X=matrix,
        y=labels,
        coords=coords,
        ids=ids,
        blocks=blocks,
        source=source or stored_source,
        metadata=metadata,
    )


def _coords_from_npz(data: np.lib.npyio.NpzFile, keys: set[str]) -> np.ndarray | None:
    if "coords" in keys:
        return np.asarray(data["coords"])
    if "xy" in keys:
        return np.asarray(data["xy"])
    for x_name, y_name in _COORD_PAIRS:
        if x_name in keys and y_name in keys:
            return np.column_stack(
                [
                    np.asarray(data[x_name], dtype=np.float64),
                    np.asarray(data[y_name], dtype=np.float64),
                ]
            )
    return None


def _labels_from_npz(
    path: Path,
    *,
    label_col: str | None,
    id_col: str | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    data = _read_archive(path)
    try:
        keys = set(data.files)
        label_key = label_col if label_col in keys else _first_key(keys, ("y", "label", "labels"))
        id_key = id_col if id_col in keys else _first_key(keys, ("ids", "id"))
        if label_key is None or id_key is None:
            raise ValueError("label npz must contain ids and y (or label)")
        coords = _coords_from_npz(data, keys)
        ids = np.asarray(data[id_key])
        labels = np.asarray(data[label_key])
    finally:
        data.close()
    return ids, labels, coords


def _read_frame(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".geoparquet"}:
        return pd.read_parquet(path)
    raise ValueError(f"cannot read a table from {path.name}")


def _matrix_from_frame(
    frame: pd.DataFrame,
    *,
    embedding_col: str,
    embedding_prefix: str | None,
    explicit: bool,
) -> tuple[np.ndarray, list[str] | None]:
    columns = [str(column) for column in frame.columns]
    if embedding_prefix is not None:
        if embedding_prefix == "":
            raise ValueError("embedding prefix must not be empty")
        names = _prefix_columns(columns, embedding_prefix)
        return _numeric_matrix(frame, names), names
    vector_col = _vector_column(frame, embedding_col, explicit)
    if vector_col is not None:
        if not _is_vector_column(frame[vector_col]):
            raise ValueError(
                f"column {vector_col!r} is not a list of embeddings. "
                "Use --embedding-prefix for one column per dimension."
            )
        return _stack_vectors(frame[vector_col]), None
    names = _wide_columns(columns)
    if names:
        return _numeric_matrix(frame, names), names
    raise ValueError(
        "could not find embeddings. Add a list column named 'embedding' "
        "or dimension columns named emb_0, embedding_0, or A00, A01, ..."
    )


def _vector_column(frame: pd.DataFrame, embedding_col: str, explicit: bool) -> str | None:
    if explicit:
        if embedding_col not in frame.columns:
            return None
        return embedding_col
    if embedding_col in frame.columns and (
        _is_vector_column(frame[embedding_col]) or embedding_col in _VECTOR_NAMES
    ):
        return embedding_col
    for name in ("embedding", "embeddings", "vector"):
        if name in frame.columns and _is_vector_column(frame[name]):
            return name
    return None


def _is_vector_column(series: pd.Series) -> bool:
    for value in series.tolist():
        if _is_missing(value):
            continue
        value = _vector_cell(value)
        if isinstance(value, np.ndarray):
            return value.ndim == 1 and value.size >= 1
        if isinstance(value, (list, tuple)):
            return len(value) >= 1
        return False
    return False


def _stack_vectors(series: pd.Series) -> np.ndarray:
    rows: list[np.ndarray] = []
    width: int | None = None
    for index, value in enumerate(series.tolist()):
        if _is_missing(value):
            raise ValueError(f"embedding is missing on row {index}")
        cell = _vector_cell(value)
        if isinstance(cell, np.ndarray):
            raw: np.ndarray | list[object] | tuple[object, ...] = cell
        elif isinstance(cell, (list, tuple)):
            raw = cell
        else:
            raise ValueError(f"embedding on row {index} is not a 1D vector")
        try:
            row = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"embedding on row {index} is not numeric") from exc
        if row.ndim != 1:
            raise ValueError(f"embedding on row {index} is not a 1D vector")
        if width is None:
            width = int(row.shape[0])
        elif row.shape[0] != width:
            raise ValueError("embedding vectors must share one length")
        rows.append(row)
    if not rows or width is None or width == 0:
        raise ValueError("embedding column is empty")
    return np.vstack(rows)


def _numeric_matrix(frame: pd.DataFrame, names: list[str]) -> np.ndarray:
    try:
        matrix = frame.loc[:, names].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"embedding columns {names[0]}..{names[-1]} are not numeric") from exc
    if matrix.ndim != 2:
        raise ValueError("embedding columns did not form a 2D matrix")
    return matrix


def _wide_columns(columns: list[str]) -> list[str]:
    matched = [name for name in columns if _wide_suffix(name) is not None]
    if len(matched) < 2:
        return []
    return sorted(matched, key=lambda name: (_wide_suffix(name) or 0, name))


def _wide_suffix(name: str) -> int | None:
    for prefix in ("embedding_", "emb_", "A"):
        if name.startswith(prefix):
            suffix = name[len(prefix) :]
            if suffix.isdigit():
                return int(suffix)
    return None


def _prefix_columns(columns: list[str], prefix: str) -> list[str]:
    matched = [name for name in columns if name.startswith(prefix)]
    if len(matched) < 1:
        raise ValueError(f"no columns start with {prefix!r}")

    def sort_key(name: str) -> tuple[int, int, str]:
        suffix = name[len(prefix) :]
        if suffix.isdigit():
            return (0, int(suffix), name)
        return (1, 0, name)

    return sorted(matched, key=sort_key)


def _labels_from_frame(
    frame: pd.DataFrame,
    label_col: str | None,
) -> tuple[np.ndarray | None, str | None]:
    if label_col is not None:
        if label_col not in frame.columns:
            raise ValueError(f"label column {label_col!r} is not in the file")
        return _normalize_labels(frame[label_col]), label_col
    for name in _LABEL_CANDIDATES:
        if name in frame.columns:
            return _normalize_labels(frame[name]), name
    if "y" in frame.columns and "x" not in frame.columns:
        return _normalize_labels(frame["y"]), "y"
    return None, None


def _ids_from_frame(frame: pd.DataFrame, id_col: str | None, *, required: bool) -> np.ndarray | None:
    name = id_col
    if name is None:
        for candidate in _ID_CANDIDATES:
            if candidate in frame.columns:
                name = candidate
                break
    if name is None:
        if required:
            raise ValueError("labels file needs an id column")
        return None
    if name not in frame.columns:
        raise ValueError(f"id column {name!r} is not in the file")
    values = frame[name].tolist()
    if any(_is_missing(value) for value in values):
        raise ValueError(f"id column {name!r} has missing values")
    return np.asarray(values, dtype=object) if _needs_object(values) else np.asarray(values)


def _coords_from_frame(
    frame: pd.DataFrame,
    path: Path,
    x_col: str | None,
    y_col: str | None,
    *,
    reserved: set[str],
) -> np.ndarray | None:
    if x_col or y_col:
        if not x_col or not y_col:
            raise ValueError("pass both --x-col and --y-col")
        return _xy_columns(frame, x_col, y_col)
    geometry = _geometry_name(path, [str(column) for column in frame.columns])
    if geometry is not None and geometry not in reserved:
        return _coords_from_geometry(frame[geometry])
    for x_name, y_name in _COORD_PAIRS:
        if x_name in reserved or y_name in reserved:
            continue
        if x_name in frame.columns and y_name in frame.columns:
            if _is_vector_column(frame[x_name]) or _is_vector_column(frame[y_name]):
                continue
            return _xy_columns(frame, x_name, y_name)
    for name in (".geo", "geojson"):
        if name in frame.columns and name not in reserved:
            return _coords_from_geojson(frame[name])
    return None


def _xy_columns(frame: pd.DataFrame, x_col: str, y_col: str) -> np.ndarray:
    if x_col not in frame.columns or y_col not in frame.columns:
        raise ValueError(f"coordinate columns {x_col!r} and {y_col!r} were not both found")
    try:
        coords = np.column_stack(
            [
                frame[x_col].to_numpy(dtype=np.float64),
                frame[y_col].to_numpy(dtype=np.float64),
            ]
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"coordinate columns {x_col!r} and {y_col!r} are not numeric") from exc
    return coords


def _geometry_name(path: Path, columns: list[str]) -> str | None:
    if path.suffix.lower() in {".parquet", ".geoparquet"}:
        schema = pq.read_schema(path)
        raw = None if schema.metadata is None else schema.metadata.get(b"geo")
        if raw:
            try:
                meta = json.loads(raw)
            except json.JSONDecodeError:
                meta = None
            if isinstance(meta, dict):
                primary = meta.get("primary_column")
                if isinstance(primary, str) and primary in columns:
                    return primary
    for name in _GEOMETRY_CANDIDATES:
        if name in columns:
            return name
    return None


def _coords_from_geometry(series: pd.Series) -> np.ndarray:
    coords = np.empty((len(series), 2), dtype=np.float64)
    for index, value in enumerate(series.tolist()):
        if _is_missing(value):
            raise ValueError(f"geometry is missing on row {index}")
        try:
            coords[index] = representative_xy(_as_wkb(value))
        except ValueError as exc:
            raise ValueError(f"row {index}: {exc}") from exc
    return coords


def _as_wkb(value: object) -> bytes:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, str):
        text = value.strip()
        if text.startswith(("0x", "0X")):
            text = text[2:]
        try:
            return bytes.fromhex(text)
        except ValueError as exc:
            raise ValueError("geometry value is not WKB or hex WKB") from exc
    raise ValueError(f"unsupported geometry value type: {type(value).__name__}")


def _normalize_labels(series: pd.Series) -> np.ndarray | None:
    values: list[object] = []
    present = False
    missing = False
    for value in series.tolist():
        if _is_missing(value):
            values.append(None)
            missing = True
        else:
            if isinstance(value, np.generic):
                value = value.item()
            values.append(value)
            present = True
    if not present:
        return None
    if missing:
        return np.asarray(values, dtype=object)
    return np.asarray(values)


def _column(frame: pd.DataFrame, name: str) -> np.ndarray:
    if name not in frame.columns:
        raise ValueError(f"column {name!r} is not in the file")
    values = frame[name].tolist()
    if any(_is_missing(value) for value in values):
        raise ValueError(f"column {name!r} has missing values")
    return np.asarray(values)


def _write_csv(table: EmbeddingTable, path: Path) -> None:
    frame = pd.DataFrame({f"emb_{i}": table.X[:, i] for i in range(table.n_features)})
    if table.ids is not None:
        frame.insert(0, "id", table.ids)
    if table.coords is not None:
        frame["x"] = table.coords[:, 0]
        frame["y"] = table.coords[:, 1]
    if table.blocks is not None:
        frame["block"] = table.blocks
    if table.y is not None:
        frame["label"] = table.y
    frame.to_csv(path, index=False)


def _write_parquet(table: EmbeddingTable, path: Path, *, geometry: bool) -> None:
    arrays: list[pa.Array] = []
    names: list[str] = []
    if table.ids is not None:
        arrays.append(pa.array(_plain(table.ids)))
        names.append("id")
    arrays.append(pa.array(np.asarray(table.X).tolist(), type=pa.list_(pa.float64())))
    names.append("embedding")
    if table.y is not None:
        arrays.append(pa.array(_plain(table.y)))
        names.append("label")
    if table.blocks is not None:
        arrays.append(pa.array(_plain(table.blocks)))
        names.append("block")
    file_meta: dict[bytes, bytes] = {}
    record: dict[str, object] = {}
    if table.source:
        record["source"] = table.source
    if table.metadata.get("synthetic"):
        record["synthetic"] = True
    if record:
        file_meta[b"embed_head"] = json.dumps(record).encode("utf-8")
    if table.coords is not None:
        arrays.append(pa.array(np.asarray(table.coords[:, 0], dtype=np.float64)))
        names.append("x")
        arrays.append(pa.array(np.asarray(table.coords[:, 1], dtype=np.float64)))
        names.append("y")
        if geometry:
            blobs = [pack_point(float(x), float(y)) for x, y in table.coords]
            arrays.append(pa.array(blobs, type=pa.binary()))
            names.append("geometry")
            file_meta[b"geo"] = json.dumps(
                {
                    "version": "1.1.0",
                    "primary_column": "geometry",
                    "columns": {
                        "geometry": {
                            "encoding": "WKB",
                            "geometry_types": ["Point"],
                        }
                    },
                }
            ).encode("utf-8")
    elif geometry:
        raise ValueError("GeoParquet output needs coordinates")
    schema = pa.schema(
        [(name, array.type) for name, array in zip(names, arrays, strict=True)],
        metadata=file_meta or None,
    )
    pq.write_table(pa.Table.from_arrays(arrays, schema=schema), path)


def _plain(values: np.ndarray) -> list[object]:
    array = np.asarray(values)
    if array.dtype == object:
        return array.tolist()
    return array.tolist()


def _embed_head_meta(path: Path) -> dict[str, object]:
    if path.suffix.lower() not in {".parquet", ".geoparquet"}:
        return {}
    schema = pq.read_schema(path)
    if schema.metadata is None or b"embed_head" not in schema.metadata:
        return {}
    try:
        payload = json.loads(schema.metadata[b"embed_head"])
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, dict):
        return {}
    return payload


def _npz_text(data: object, key: str) -> str | None:
    files = getattr(data, "files", ())
    if key not in files:
        return None
    value = np.asarray(data[key])  # type: ignore[index]
    if value.shape != ():
        return None
    text = str(value.item()).strip()
    return text or None


def _existing(path: str | Path) -> Path:
    file = Path(path)
    if not file.is_file():
        raise ValueError(f"file not found: {file}")
    return file


def _reject_direct_vector_gis(suffix: str) -> None:
    raise ValueError(
        f"{suffix} is not read directly. Save the table as GeoParquet, "
        "Parquet, or CSV with x and y columns."
    )


def _first_key(keys: set[str], candidates: tuple[str, ...]) -> str | None:
    for name in candidates:
        if name in keys:
            return name
    return None


def _key(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    return value


def _needs_object(values: list[object]) -> bool:
    kinds = {type(value) for value in values}
    return len(kinds) > 1 or str in kinds


def _savez(path: Path, payload: dict[str, np.ndarray]) -> None:
    # NumPy's stub types **kwargs as bool. The values are arrays.
    np.savez(path, **payload)  # type: ignore[arg-type]


def _read_array(path: Path) -> np.ndarray:
    try:
        loaded = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f"could not read {path.name} without pickle") from exc
    return np.asarray(loaded)


def _read_archive(path: Path) -> np.lib.npyio.NpzFile:
    try:
        return np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f"could not read {path.name} without pickle") from exc


def _sample_matrix(array: np.ndarray, *, what: str) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim == 3:
        shape = tuple(int(size) for size in array.shape)
        raise ValueError(
            f"{what} has shape {shape}. That is a raster cube. "
            "Flatten it to one row per sample, with coordinates, before loading."
        )
    if array.ndim != 2 or int(array.shape[1]) == 0:
        raise ValueError(f"{what} must have shape (n_samples, n_features), got {array.shape}")
    return array


def _vector_cell(value: object) -> object:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if len(text) < 2 or text[0] != "[" or text[-1] != "]":
        return value
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return value
    if isinstance(parsed, list):
        return parsed
    return value


def _coords_from_geojson(series: pd.Series) -> np.ndarray:
    coords = np.empty((len(series), 2), dtype=np.float64)
    for index, value in enumerate(series.tolist()):
        if _is_missing(value):
            raise ValueError(f".geo is missing on row {index}")
        coords[index] = geojson_xy(value, index)
    return coords


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, (bytes, str, list, tuple, dict)):
        return False
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    if np.ndim(missing) != 0:
        return False
    return bool(missing)
