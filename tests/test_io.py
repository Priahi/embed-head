"""Loaders for Parquet, GeoParquet, CSV, and NumPy."""

import struct

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from embed_head.io import join_labels, load_embeddings, load_label_frame, write_embeddings
from embed_head.schema import EmbeddingTable, infer_task
from embed_head.synthetic import make_table, write_fixture
from embed_head.wkb import pack_point, representative_xy


def test_infer_task() -> None:
    assert infer_task(np.array(["a", "b"])) == "classification"
    assert infer_task(np.array([0, 1, 1, 0])) == "classification"
    assert infer_task(np.array([0.0, 1.0, 1.0, 0.0])) == "classification"
    assert infer_task(np.array([0.2, 1.4, 3.1, 8.0])) == "regression"
    assert infer_task(np.arange(30)) == "regression"


def test_parquet_roundtrip_preserves_synthetic_flag(tmp_path) -> None:
    path = tmp_path / "samples.parquet"
    original = write_fixture(path, n=36, d=4, seed=1)
    loaded = load_embeddings(path)
    assert loaded.source == "synthetic"
    assert loaded.metadata["synthetic"] is True
    np.testing.assert_allclose(loaded.X, original.X)
    np.testing.assert_array_equal(loaded.y, original.y)
    np.testing.assert_allclose(loaded.coords, original.coords)


def test_geoparquet_point_roundtrip(tmp_path) -> None:
    path = tmp_path / "samples.geoparquet"
    write_fixture(path, n=25, d=3, seed=2)
    loaded = load_embeddings(path)
    np.testing.assert_allclose(loaded.coords, make_table(n=25, d=3, seed=2).coords)


def test_polygon_vertex_mean_and_ewkb_point(tmp_path) -> None:
    ring = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0), (0.0, 0.0)]
    polygon = struct.pack("<BII", 1, 3, 1) + struct.pack("<I", len(ring))
    polygon += b"".join(struct.pack("<dd", x, y) for x, y in ring)
    assert representative_xy(polygon) == (1.0, 1.0)

    srid_point = struct.pack("<BIIdd", 1, 1 | 0x20000000, 4326, 10.0, 20.0)
    assert representative_xy(srid_point) == (10.0, 20.0)
    point_z = struct.pack("<BIddd", 1, 1001, 1.0, 2.0, 3.0)
    assert representative_xy(point_z) == (1.0, 2.0)
    assert representative_xy(pack_point(-3.5, 4.25)) == (-3.5, 4.25)
    with pytest.raises(ValueError, match="truncated"):
        representative_xy(b"\x01\x01\x00")

    path = tmp_path / "poly.parquet"
    table = pa.table(
        {
            "embedding": pa.array([[1.0, 0.0], [0.0, 1.0]], type=pa.list_(pa.float64())),
            "label": [0, 1],
            "geometry": pa.array([polygon, pack_point(5.0, 6.0)], type=pa.binary()),
        }
    )
    table = table.replace_schema_metadata(
        {
            b"geo": (
                b'{"version":"1.1.0","primary_column":"geometry",'
                b'"columns":{"geometry":{"encoding":"WKB","geometry_types":["Polygon","Point"]}}}'
            )
        }
    )
    pq.write_table(table, path)
    loaded = load_embeddings(path)
    np.testing.assert_allclose(loaded.coords[0], [1.0, 1.0])
    np.testing.assert_allclose(loaded.coords[1], [5.0, 6.0])


def test_wide_columns_are_sorted_numerically(tmp_path) -> None:
    frame = pd.DataFrame(
        {
            "A10": [3.0, 4.0],
            "A2": [1.0, 2.0],
            "label": [0, 1],
            "A1": [5.0, 6.0],
            "lon": [10.0, 11.0],
            "lat": [1.0, 2.0],
        }
    )
    path = tmp_path / "wide.parquet"
    frame.to_parquet(path, index=False)
    loaded = load_embeddings(path)
    assert loaded.feature_names == ["A1", "A2", "A10"]
    np.testing.assert_allclose(loaded.X[0], [5.0, 1.0, 3.0])
    np.testing.assert_allclose(loaded.coords[1], [11.0, 2.0])


def test_csv_and_prefix(tmp_path) -> None:
    frame = pd.DataFrame(
        {
            "id": [7, 8],
            "band_2": [0.2, 0.3],
            "band_10": [1.0, 1.5],
            "band_1": [0.0, 0.1],
            "x": [0.0, 1.0],
            "y": [2.0, 3.0],
            "label": ["water", "forest"],
        }
    )
    path = tmp_path / "bands.csv"
    frame.to_csv(path, index=False)
    loaded = load_embeddings(path, embedding_prefix="band_")
    assert loaded.feature_names == ["band_1", "band_2", "band_10"]
    assert loaded.y.tolist() == ["water", "forest"]
    np.testing.assert_allclose(loaded.X[0], [0.0, 0.2, 1.0])


def test_npz_and_npy(tmp_path) -> None:
    table = make_table(n=16, d=4, seed=3)
    npz_path = tmp_path / "emb.npz"
    write_embeddings(table, npz_path)
    loaded = load_embeddings(npz_path)
    np.testing.assert_allclose(loaded.X, table.X)
    assert loaded.metadata["synthetic"] is True

    npy_path = tmp_path / "emb.npy"
    np.save(npy_path, table.X)
    matrix_only = load_embeddings(npy_path)
    assert matrix_only.y is None
    assert matrix_only.coords is None
    np.testing.assert_allclose(matrix_only.X, table.X)


def test_join_labels_by_id(tmp_path) -> None:
    embeddings = tmp_path / "emb.parquet"
    labels = tmp_path / "labels.parquet"
    frame = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "embedding": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            "x": [0.0, 1.0, 2.0],
            "y": [0.0, 0.0, 0.0],
        }
    )
    frame.to_parquet(embeddings, index=False)
    pd.DataFrame({"id": [3, 1, 2], "label": ["c", "a", "b"]}).to_parquet(labels, index=False)
    loaded = load_embeddings(embeddings, labels_path=labels)
    assert loaded.y.tolist() == ["a", "b", "c"]

    ids, y, coords = load_label_frame(labels)
    assert coords is None
    assert join_labels(load_embeddings(embeddings), ids, y).y.tolist() == ["a", "b", "c"]


def test_ragged_embeddings_and_missing_files(tmp_path) -> None:
    path = tmp_path / "ragged.parquet"
    table = pa.table(
        {
            "embedding": pa.array([[1.0, 2.0], [3.0]], type=pa.list_(pa.float64())),
            "label": [0, 1],
        }
    )
    pq.write_table(table, path)
    with pytest.raises(ValueError, match="share one length"):
        load_embeddings(path)
    with pytest.raises(ValueError, match="file not found"):
        load_embeddings(tmp_path / "missing.parquet")
    gpkg = tmp_path / "places.gpkg"
    gpkg.write_bytes(b"")
    with pytest.raises(ValueError, match="not read directly"):
        load_embeddings(gpkg)


def test_earth_engine_csv_and_json_vectors(tmp_path) -> None:
    frame = pd.DataFrame(
        {
            "system:index": ["a", "b"],
            ".geo": [
                '{"type":"Point","coordinates":[10.5, 20.25]}',
                '{"type":"Polygon","coordinates":[[[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]]}',
            ],
            "A10": [0.3, 0.6],
            "A00": [0.1, 0.4],
            "A01": [0.2, 0.5],
            "label": ["forest", "water"],
        }
    )
    path = tmp_path / "ee.csv"
    frame.to_csv(path, index=False)
    loaded = load_embeddings(path, source="alphaearth")
    assert loaded.feature_names == ["A00", "A01", "A10"]
    assert loaded.ids.tolist() == ["a", "b"]
    assert loaded.y.tolist() == ["forest", "water"]
    np.testing.assert_allclose(loaded.coords[0], [10.5, 20.25])
    np.testing.assert_allclose(loaded.coords[1], [1.0, 1.0])
    np.testing.assert_allclose(loaded.X[0], [0.1, 0.2, 0.3])

    vectors = tmp_path / "vectors.csv"
    pd.DataFrame(
        {
            "embedding": ["[1.0, 2.0]", "[3.0, 4.0]"],
            "lon": [8.0, 9.0],
            "lat": [1.0, 2.0],
            "label": [0, 1],
        }
    ).to_csv(vectors, index=False)
    stacked = load_embeddings(vectors)
    np.testing.assert_allclose(stacked.X[1], [3.0, 4.0])
    np.testing.assert_allclose(stacked.coords[0], [8.0, 1.0])


def test_clay_geoparquet_and_lat_lon_npz(tmp_path) -> None:
    path = tmp_path / "chips.parquet"
    table = pa.table(
        {
            "embeddings": pa.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], type=pa.list_(pa.float64())),
            "label": ["a", "b"],
            "geometry": pa.array([pack_point(10.0, 20.0), pack_point(11.0, 21.0)], type=pa.binary()),
        }
    )
    table = table.replace_schema_metadata(
        {
            b"geo": (
                b'{"version":"1.1.0","primary_column":"geometry",'
                b'"columns":{"geometry":{"encoding":"WKB","geometry_types":["Point"]}}}'
            )
        }
    )
    pq.write_table(table, path)
    loaded = load_embeddings(path, source="clay")
    assert loaded.source == "clay"
    np.testing.assert_allclose(loaded.X[0], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(loaded.coords[0], [10.0, 20.0])

    npz_path = tmp_path / "rows.npz"
    np.savez(
        npz_path,
        embeddings=np.array([[1.0, 0.0], [0.0, 1.0]]),
        y=np.array([0, 1]),
        lon=np.array([-1.0, -1.1]),
        lat=np.array([52.0, 52.1]),
    )
    from_npz = load_embeddings(npz_path)
    np.testing.assert_allclose(from_npz.coords[1], [-1.1, 52.1])
    assert from_npz.y.tolist() == [0, 1]


def test_raster_cube_is_rejected(tmp_path) -> None:
    npy_path = tmp_path / "tile.npy"
    np.save(npy_path, np.zeros((3, 4, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="raster cube"):
        load_embeddings(npy_path)
    npz_path = tmp_path / "tile.npz"
    np.savez(npz_path, X=np.zeros((2, 2, 4)))
    with pytest.raises(ValueError, match="raster cube"):
        load_embeddings(npz_path)


def test_duplicate_label_ids_raise(tmp_path) -> None:
    embeddings = EmbeddingTable(
        X=np.ones((2, 2)),
        ids=np.array([1, 1]),
        coords=np.zeros((2, 2)),
    )
    with pytest.raises(ValueError, match="duplicate ids in embeddings"):
        join_labels(embeddings, np.array([1]), np.array(["a"]))
