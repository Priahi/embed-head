# embed-head

Spatial-block linear and logistic probes for frozen Earth observation embeddings.

Nearby embeddings tend to resemble each other. A random train/test split then puts near-duplicates on both sides, and the score looks better than the same model would on a new place. embed-head fits a small scikit-learn head on a table you already have, holds out whole geographic blocks, and writes the score with a reliability diagram.

It does not download imagery or embeddings, and it does not train a foundation model.

Write-ups: [parsariahi.com](https://parsariahi.com). Source: [github.com/Priahi/embed-head](https://github.com/Priahi/embed-head).

## Install

```bash
pip install embed-head
```

Python 3.11, 3.12, or 3.13. From a checkout:

```bash
pip install -e ".[dev]"
```

Fitting and the tests run on CPU and do not need a network.

## Quickstart

```bash
embed-head fixture --output samples.parquet
embed-head fit \
  --embeddings samples.parquet \
  --head logistic \
  --cv spatial-blocks \
  --block-size 250 \
  --model model.npz \
  --report report.json \
  --report-md report.md
embed-head predict \
  --embeddings samples.parquet \
  --model model.npz \
  --output predictions.parquet
```

`samples.parquet` is a synthetic grid. The report sets `synthetic` to true. On that fixture, with scikit-learn 1.10, a logistic probe, sigmoid calibration, 5 spatial folds, and a block size of 250, the pooled out-of-fold scores were:

| Metric | Pooled |
| --- | --- |
| accuracy | 0.735 |
| balanced accuracy | 0.727 |
| macro F1 | 0.718 |
| ROC AUC | 0.721 |
| Brier | 0.221 |
| log loss | 1.001 |
| ECE | 0.152 |

That run used 16 blocks. Test folds held 75 to 100 rows, and the buffer removed none. Quote `metrics_pooled` in the JSON report. `metrics_mean` and `metrics_std` describe how that score moves from fold to fold. `spatial` records the block count, the buffer removals, and the test-fold sizes. `cv: none` is a resubstitution score, and the report says so.

## Python

```python
from embed_head import fit_probe, load_embeddings, load_model, save_model

table = load_embeddings("samples.parquet")
result = fit_probe(
    table,
    head="logistic",
    cv="spatial-blocks",
    block_size=250,
)
print(result.report.metrics_pooled["accuracy"])
print(result.report.spatial_summary())
save_model(result.model, "model.npz")
model = load_model("model.npz")
print(model.predict(table.X[:4]))
```

## Input tables

One row per sample. The loader reads Parquet, GeoParquet, CSV, `.npy`, and `.npz`.

An embedding is either:

- a list column named `embedding`, `embeddings`, or `vector` (a JSON list in a CSV cell is accepted)
- one numeric column per dimension, named `emb_0`, `embedding_0`, or `A00`, `A01`, ... in numeric order

A label column is named `label`, `labels`, `class`, `target`, or `y` when there is no `x` column. Pass `--label-col` for another name.

Coordinates come from:

- a GeoParquet geometry column (WKB)
- an Earth Engine `.geo` column (GeoJSON)
- `x`/`y`, `lon`/`lat`, `longitude`/`latitude`, or `easting`/`northing`

Ids, when present, are `id`, `sample_id`, or `system:index`. A separate labels file joins on that id with `--labels`.

NumPy `.npz` uses `X` or `embeddings` with shape `(n, d)`, optional `y`, and `coords` with shape `(n, 2)`, or separate `lon` and `lat` arrays. `.npy` is the matrix alone.

A raster cube shaped `(height, width, channels)` is rejected. Flatten it to one row per sample and attach coordinates first. GeoTIFF, GeoPackage, and GeoJSON files are rejected. Save a table instead.

### Tessera

Tessera embeddings are 128-dimensional. Export dequantized rows, not a quantized `(height, width, 128)` tile. Use an `embedding` list or columns `A00` through `A127`, plus coordinates and a label. Pass `--source tessera`. The report copies the CC0-1.0 notice. Different Tessera versions are different feature spaces, so keep one version in a fit. A width other than 128 is a warning, not an error.

### Clay

Clay v1.5 class-token embeddings are 1024-dimensional. Published chip catalogs are often GeoParquet with a `geometry` column and an `embeddings` list. Pass `--source clay`. Licences on published files include CC-BY and ODC-BY. The report names both and tells you to use the notice on the file you loaded.

### Earth Engine Satellite Embedding

`GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` has bands `A00` through `A63`. An `Export.table.toDrive` CSV can contain those columns, a label, and a `.geo` Point. Pass `--source alphaearth`. The report copies the CC-BY-4.0 attribution.

`embed-head sources` prints the recorded notices. Any other frozen table is welcome: pass `--source your-name`. The report then says that this package has no licence on file for that name. Record the licence before you publish the numbers.

## Spatial blocks

Blocks are squares of `--block-size` in the file's units (degrees, metres, or a local grid). The splitter does not reproject, and distance is Euclidean in those units, not geodesic. A block size of `0.1` on longitude and latitude is 0.1 degrees.

`--assignment systematic` deals blocks round-robin, so each fold still sees the map and no test point shares a block with a training point. `--assignment contiguous` gives each fold a spatial chunk of that same order. `--buffer` drops training points closer than that distance to a test point. Removed points are counted on the fold. They are in neither side of that fold.

The JSON field `spatial` and the Markdown section "Spatial blocks" record the occupied block count, test-fold sizes, and how many training rows the buffer removed.

`--cv kfold` is an ordinary shuffled split, there so you can see the optimistic number next to the spatial one. A unit test locks the gap: when the label is constant inside each block and the only features are the coordinates, a k-NN under shuffled folds memorizes the neighbors, and the same model under spatial blocks does not.

Roberts et al. (2017, [doi:10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881)) and the blockCV package (Valavi et al. 2019, [doi:10.1111/2041-210X.13107](https://doi.org/10.1111/2041-210X.13107)) describe this kind of split.

## Scores

Classification reports include accuracy, balanced accuracy, macro F1, log loss, Brier score, ROC AUC, and expected calibration error (ECE) on the top-label confidence. Binary Brier uses the probability of `classes[1]` (the second label in sorted order). Multiclass Brier is the mean squared error against the one-hot label. ECE uses ten equal-width confidence bins. ROC AUC is omitted on a fold that contains a single class.

Regression reports include RMSE, MAE, and R². R² is omitted when the labels in that fold do not vary.

Calibration (`--calibrate sigmoid` or `isotonic`; the default for classification is sigmoid) fits Platt scaling or isotonic regression on held-out blocks inside each training fold, then again for the model file. The classifier inside the saved file does not see those calibration rows. `--calibrate none` leaves probabilities as the estimator produced them. A ridge classifier's uncalibrated probabilities are a softmax of its decision values, and the report says so.

Task detection treats strings as classes, and treats integer or nearly integer labels with at most 20 distinct values as classes. Pass `--task regression` for integer counts.

Heads are `linear` (ordinary least squares, or unpenalized logistic), `logistic` (L2 logistic), `ridge`, `mlp`, and `knn`.

## Model files

`save_model` writes a `.npz` archive. The archive contains float arrays (coefficients, intercept, scaler mean and scale, and, for an MLP or a k-NN, the layer weights or the stored training rows) and one JSON object under the array name `meta`. The format name is `embed-head.probe` and the format version is 1. `load_model` reads it with `numpy.load(..., allow_pickle=False)`. Loading the file does not execute code stored in it.

Paths ending in `.joblib`, `.pkl`, or `.pickle` are refused.

## Compare two tables

```bash
embed-head compare \
  --embeddings tessera.parquet alphaearth.parquet \
  --names tessera alphaearth \
  --head logistic \
  --cv spatial-blocks \
  --block-size 0.1 \
  --report comparison.json \
  --report-md comparison.md
```

## Limitations

- The loader reads tables. GeoTIFF, GeoPackage, and GeoJSON files are rejected.
- Tessera `.npy` tiles are often quantized and shaped `(height, width, 128)`. Dequantize and flatten them before loading. This package does not apply a scale sidecar.
- Block distance is Euclidean in file units. Degree coordinates are not metres, and distance stretches with latitude.
- Polygon coordinates are the mean of the vertices, with a repeated closing vertex dropped. That is not an area-weighted centroid.
- A linear or logistic probe is a linear readout of a frozen embedding. MLP and k-NN are included when you want a nonlinear comparison. Small blocks can still let a k-NN memorize neighbors inside the block.
- `cv=none` scores the same rows it fits. Shuffled k-fold can place nearby rows on both sides. For a new place, quote the spatial-block score.
- The saved classifier holds calibration rows out of its own fit, so those rows are absent from the artifact even though they were in the table.
- Known-source licences are copies of public notices. Check the file you used before you publish a number.

## Development

```bash
pip install -e ".[dev]"
ruff check
mypy
pytest
embed-head --help
```

The tests build their own fixtures in memory. They do not download data.

## Licence

The code is Apache-2.0. Embedding datasets stay under the notices above, or under the licence shipped with the file you loaded.
