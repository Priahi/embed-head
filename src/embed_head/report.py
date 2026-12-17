"""JSON and markdown reports for a fitted probe."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from embed_head._version import __version__


@dataclass
class FoldScore:
    """Metrics for one held-out fold."""

    fold: int
    n_train: int
    n_test: int
    n_removed_by_buffer: int
    metrics: dict[str, float | None]


@dataclass
class ProbeReport:
    """Spatially held-out score, plus the pooled out-of-fold score."""

    head: str
    task: str
    cv: str
    source: str | None
    licence: str | None
    attribution: str | None
    n_samples: int
    n_features: int
    n_splits: int
    block_size: float | None
    buffer: float
    assignment: str | None
    calibration_method: str | None
    synthetic: bool
    classes: list[object] | None
    metrics_mean: dict[str, float | None]
    metrics_std: dict[str, float | None]
    metrics_pooled: dict[str, float | None]
    reliability: list[dict[str, float | int | None]] = field(default_factory=list)
    folds: list[FoldScore] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    model_fit_samples: int | None = None
    model_calibration_samples: int | None = None
    n_blocks: int | None = None

    def spatial_summary(self) -> dict[str, object] | None:
        """Block counts for a spatial split. ``None`` for other splits."""
        if self.cv != "spatial-blocks":
            return None
        test_counts = [fold.n_test for fold in self.folds]
        removed = sum(fold.n_removed_by_buffer for fold in self.folds)
        return {
            "n_blocks": self.n_blocks,
            "block_size": self.block_size,
            "buffer": self.buffer,
            "assignment": self.assignment,
            "n_splits": self.n_splits,
            "n_removed_by_buffer": int(removed),
            "test_count_min": min(test_counts) if test_counts else None,
            "test_count_max": max(test_counts) if test_counts else None,
            "coordinate_distance": "euclidean in the file's coordinate units",
            "block_rule": "a test point never shares a block with a training point",
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "embed_head_version": __version__,
            "head": self.head,
            "task": self.task,
            "cv": self.cv,
            "source": self.source,
            "licence": self.licence,
            "attribution": self.attribution,
            "synthetic": self.synthetic,
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "n_splits": self.n_splits,
            "block_size": self.block_size,
            "buffer": self.buffer,
            "assignment": self.assignment,
            "calibration_method": self.calibration_method,
            "classes": None if self.classes is None else [_json_scalar(c) for c in self.classes],
            "metrics_mean": _json_map(self.metrics_mean),
            "metrics_std": _json_map(self.metrics_std),
            "metrics_pooled": _json_map(self.metrics_pooled),
            "reliability": self.reliability,
            "folds": [
                {
                    "fold": fold.fold,
                    "n_train": fold.n_train,
                    "n_test": fold.n_test,
                    "n_removed_by_buffer": fold.n_removed_by_buffer,
                    "metrics": _json_map(fold.metrics),
                }
                for fold in self.folds
            ],
            "warnings": list(self.warnings),
            "model_fit_samples": self.model_fit_samples,
            "model_calibration_samples": self.model_calibration_samples,
            "spatial": self.spatial_summary(),
        }

    def to_markdown(self) -> str:
        lines = [
            "# embed-head report",
            "",
            f"- Head: `{self.head}`",
            f"- Task: `{self.task}`",
            f"- Split: `{self.cv}`",
            f"- Samples: {self.n_samples}",
            f"- Features: {self.n_features}",
        ]
        if self.source:
            lines.append(f"- Source: `{self.source}`")
        if self.licence:
            lines.append(f"- Embedding licence: `{self.licence}`")
        if self.cv == "spatial-blocks":
            size = "auto" if self.block_size is None else f"{self.block_size:g}"
            lines.append(
                f"- Blocks: {self.n_splits} folds, block size {size}, "
                f"buffer {self.buffer:g}, assignment `{self.assignment}`"
            )
        elif self.cv == "kfold":
            lines.append(
                "- Shuffled folds can place nearby rows on both sides of the score."
            )
        if self.calibration_method:
            lines.append(f"- Calibration: `{self.calibration_method}`")
        else:
            lines.append("- Calibration: none")
        if self.synthetic:
            lines.append("- Fixture: synthetic. These scores are not a map of a real place.")
        lines.extend(["", "## Pooled out-of-fold metrics", "", _metric_table(self.metrics_pooled)])
        lines.extend(["", "## Mean and spread across folds", ""])
        lines.append(_mean_std_table(self.metrics_mean, self.metrics_std))
        spatial = self.spatial_summary()
        if spatial is not None:
            lines.extend(["", "## Spatial blocks", ""])
            lines.append(
                "Each test block is absent from that fold's training rows. "
                "Distance is Euclidean in the file's coordinate units."
            )
            lines.append("")
            lines.append(f"- Occupied blocks: {spatial['n_blocks']}")
            lines.append(
                "- Test rows per fold: "
                f"{spatial['test_count_min']} to {spatial['test_count_max']}"
            )
            lines.append(
                "- Training rows removed by the buffer: "
                f"{spatial['n_removed_by_buffer']}"
            )
        if self.folds:
            lines.extend(["", "## Folds", ""])
            lines.append("| Fold | Train | Test | Removed by buffer |")
            lines.append("| --- | --- | --- | --- |")
            for fold in self.folds:
                lines.append(
                    f"| {fold.fold} | {fold.n_train} | {fold.n_test} | "
                    f"{fold.n_removed_by_buffer} |"
                )
        if self.reliability:
            lines.extend(["", "## Reliability", ""])
            lines.append("| Bin | Count | Accuracy | Confidence |")
            lines.append("| --- | --- | --- | --- |")
            for row in self.reliability:
                if not row["count"]:
                    continue
                lines.append(
                    f"| {row['bin_lo']:.1f}-{row['bin_hi']:.1f} | {row['count']} | "
                    f"{_fmt(row['accuracy'])} | {_fmt(row['confidence'])} |"
                )
        if self.attribution:
            lines.extend(["", "## Attribution", "", self.attribution])
        if self.warnings:
            lines.extend(["", "## Notes", ""])
            lines.extend(f"- {note}" for note in self.warnings)
        lines.append("")
        return "\n".join(lines)


def comparison_markdown(reports: list[ProbeReport]) -> str:
    """One table of pooled scores, one row per embedding source."""
    keys: list[str] = []
    for report in reports:
        for key in report.metrics_pooled:
            if key not in keys:
                keys.append(key)
    header = "| Source | Head | Split | " + " | ".join(keys) + " |"
    rule = "| --- | --- | --- | " + " | ".join("---" for _ in keys) + " |"
    rows = [header, rule]
    for report in reports:
        source = report.source or "(unnamed)"
        cells = " | ".join(_fmt(report.metrics_pooled.get(key)) for key in keys)
        rows.append(f"| {source} | {report.head} | {report.cv} | {cells} |")
    return "\n".join(["# embed-head comparison", "", *rows, ""])


def aggregate_folds(
    folds: list[FoldScore],
) -> tuple[dict[str, float | None], dict[str, float | None]]:
    """Mean and sample standard deviation of each metric across folds."""
    keys: list[str] = []
    for fold in folds:
        for key in fold.metrics:
            if key not in keys:
                keys.append(key)
    means: dict[str, float | None] = {}
    stds: dict[str, float | None] = {}
    for key in keys:
        values = [fold.metrics[key] for fold in folds if fold.metrics.get(key) is not None]
        if not values:
            means[key] = None
            stds[key] = None
            continue
        array = np.asarray(values, dtype=np.float64)
        means[key] = float(array.mean())
        stds[key] = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return means, stds


def _metric_table(metrics: dict[str, float | None]) -> str:
    lines = ["| Metric | Value |", "| --- | --- |"]
    for key, value in metrics.items():
        lines.append(f"| {key} | {_fmt(value)} |")
    return "\n".join(lines)


def _mean_std_table(
    means: dict[str, float | None],
    stds: dict[str, float | None],
) -> str:
    lines = ["| Metric | Mean | Std |", "| --- | --- | --- |"]
    for key, value in means.items():
        lines.append(f"| {key} | {_fmt(value)} | {_fmt(stds.get(key))} |")
    return "\n".join(lines)


def _fmt(value: object) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (float, int, np.floating, np.integer)):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return "n/a"
        return f"{number:.4f}"
    return str(value)


def _json_map(metrics: dict[str, float | None]) -> dict[str, float | None]:
    return {key: _json_float(value) for key, value in metrics.items()}


def _json_float(value: float | None) -> float | None:
    if value is None:
        return None
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _json_scalar(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    return value
