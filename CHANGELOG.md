# Changelog

## 0.1.0

First public release.

- Fit linear, logistic, ridge, MLP, and k-NN probes on frozen Earth observation embeddings.
- Score them with spatial-block cross-validation, shuffled k-fold, or resubstitution.
- Write JSON and Markdown reports with pooled metrics, fold scores, a reliability diagram, and spatial-block diagnostics (block count, test-fold sizes, rows removed by the buffer).
- Read Parquet, GeoParquet, CSV (including an Earth Engine `.geo` column and `A00`-style band columns), `.npy` sample matrices, and `.npz` tables with coordinates.
- Write fitted probes as versioned `.npz` weight files (format 1) containing arrays and JSON metadata. The loader uses `allow_pickle=False` and refuses pickle filenames.
