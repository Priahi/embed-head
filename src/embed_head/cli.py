"""Command line for fitting, scoring, and applying probe heads."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypedDict

from embed_head._version import __version__
from embed_head.heads import HEAD_NAMES
from embed_head.io import load_embeddings, write_predictions
from embed_head.probe import evaluate, fit_probe, load_model, predict, save_model
from embed_head.report import ProbeReport, comparison_markdown
from embed_head.schema import EmbeddingTable
from embed_head.sources import KNOWN_SOURCES
from embed_head.synthetic import write_fixture


def main(argv: list[str] | None = None) -> int:
    """Run the embed-head command. Returns a process status code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="embed-head",
        description=(
            "Fit a linear, logistic, ridge, MLP, or k-NN probe on frozen "
            "Earth observation embeddings and score it with spatial blocks."
        ),
    )
    parser.add_argument("--version", action="version", version=f"embed-head {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    fit = commands.add_parser("fit", help="fit a head and write a held-out report")
    _add_table_args(fit)
    fit.add_argument("--head", required=True, choices=HEAD_NAMES)
    fit.add_argument("--task", choices=("auto", "classification", "regression"), default="auto")
    fit.add_argument("--cv", default="spatial-blocks", help="spatial-blocks, kfold, or none")
    fit.add_argument("--n-splits", type=int, default=5)
    fit.add_argument("--block-size", type=float)
    fit.add_argument("--buffer", type=float, default=0.0)
    fit.add_argument("--assignment", choices=("systematic", "contiguous"), default="systematic")
    fit.add_argument(
        "--calibrate",
        choices=("auto", "sigmoid", "isotonic", "none"),
        default="auto",
    )
    fit.add_argument("--seed", type=int, default=0)
    fit.add_argument("--scale", action=argparse.BooleanOptionalAction, default=True)
    fit.add_argument("--model", required=True, help=".npz weight file for the fitted probe")
    fit.add_argument("--report", help="JSON report path")
    fit.add_argument("--report-md", help="Markdown report path")
    _add_head_args(fit)
    fit.set_defaults(func=_cmd_fit)

    predict_parser = commands.add_parser("predict", help="apply a fitted probe")
    _add_table_args(predict_parser)
    predict_parser.add_argument("--model", required=True)
    predict_parser.add_argument("--output", required=True, help=".parquet, .csv, or .npz")
    predict_parser.set_defaults(func=_cmd_predict)

    evaluate_parser = commands.add_parser("evaluate", help="score a fitted probe on labeled rows")
    _add_table_args(evaluate_parser)
    evaluate_parser.add_argument("--model", required=True)
    evaluate_parser.add_argument("--report", help="JSON metrics path")
    evaluate_parser.set_defaults(func=_cmd_evaluate)

    compare = commands.add_parser("compare", help="fit the same head on several embedding tables")
    compare.add_argument("--embeddings", nargs="+", required=True)
    compare.add_argument("--names", nargs="*", default=None)
    _add_table_args(compare, embeddings=False)
    compare.add_argument("--head", required=True, choices=HEAD_NAMES)
    compare.add_argument("--task", choices=("auto", "classification", "regression"), default="auto")
    compare.add_argument("--cv", default="spatial-blocks")
    compare.add_argument("--n-splits", type=int, default=5)
    compare.add_argument("--block-size", type=float)
    compare.add_argument("--buffer", type=float, default=0.0)
    compare.add_argument("--assignment", choices=("systematic", "contiguous"), default="systematic")
    compare.add_argument("--calibrate", choices=("auto", "sigmoid", "isotonic", "none"), default="auto")
    compare.add_argument("--seed", type=int, default=0)
    compare.add_argument("--scale", action=argparse.BooleanOptionalAction, default=True)
    compare.add_argument("--report", required=True)
    compare.add_argument("--report-md")
    _add_head_args(compare)
    compare.set_defaults(func=_cmd_compare)

    sources = commands.add_parser("sources", help="print recorded embedding-product licences")
    sources.set_defaults(func=_cmd_sources)

    fixture = commands.add_parser("fixture", help="write a deterministic synthetic embedding table")
    fixture.add_argument("--output", required=True)
    fixture.add_argument("--n", type=int, default=400)
    fixture.add_argument("--dim", type=int, default=16)
    fixture.add_argument("--task", choices=("classification", "regression"), default="classification")
    fixture.add_argument("--seed", type=int, default=0)
    fixture.set_defaults(func=_cmd_fixture)
    return parser


def _add_table_args(parser: argparse.ArgumentParser, *, embeddings: bool = True) -> None:
    if embeddings:
        parser.add_argument(
            "--embeddings",
            required=True,
            help="Parquet, GeoParquet, CSV, npy, or npz of frozen embeddings",
        )
    parser.add_argument("--labels", help="optional labels joined on the id column")
    parser.add_argument("--label-col")
    parser.add_argument("--embedding-col", default=None)
    parser.add_argument("--embedding-prefix")
    parser.add_argument("--x-col")
    parser.add_argument("--y-col")
    parser.add_argument("--id-col")
    parser.add_argument("--block-col")
    parser.add_argument(
        "--source",
        help="embedding product name. Known names: " + ", ".join(KNOWN_SOURCES),
    )


def _add_head_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--n-neighbors", type=int)
    parser.add_argument("--hidden-layer-sizes", help="for example 32 or 64,32")
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--max-iter", type=int)
    parser.add_argument("--C", type=float)
    parser.add_argument("--metric", help="k-NN distance, for example euclidean or cosine")
    parser.add_argument("--weights", choices=("uniform", "distance"))
    parser.add_argument("--activation", choices=("relu", "tanh", "logistic", "identity"))


def _cmd_fit(args: argparse.Namespace) -> int:
    table = _load(args)
    result = fit_probe(table, **_fit_kwargs(args))
    model_path = _prepare_output(args.model)
    save_model(result.model, model_path)
    print(_summary(result.report))
    print(f"wrote {model_path}")
    _write_report(result.report, args.report, args.report_md)
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    table = _load(args)
    model = load_model(args.model)
    predicted = predict(table, model)
    output = _prepare_output(args.output)
    write_predictions(
        output,
        prediction=predicted.prediction,
        proba=predicted.proba,
        classes=predicted.classes_,
        ids=predicted.ids,
    )
    print(f"wrote {output}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    table = _load(args)
    model = load_model(args.model)
    payload = evaluate(table, model)
    metrics = payload["metrics"]
    assert isinstance(metrics, dict)
    parts = [str(payload["head"]), str(payload["task"]), f"n={payload['n_samples']}"]
    for key, value in metrics.items():
        if isinstance(value, float):
            parts.append(f"{key}={value:.3f}")
    print(" ".join(parts))
    if args.report:
        _write_json(args.report, payload)
        print(f"wrote {args.report}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    names = list(args.names or [])
    if names and len(names) != len(args.embeddings):
        raise ValueError("--names must have one entry per --embeddings file")
    reports: list[ProbeReport] = []
    kwargs = _fit_kwargs(args)
    for index, path in enumerate(args.embeddings):
        table = load_embeddings(path, **_load_kwargs(args))
        if names:
            table.source = names[index]
        elif table.source is None:
            table.source = Path(path).stem
        reports.append(fit_probe(table, **kwargs).report)
    payload = {
        "embed_head_version": __version__,
        "rows": [report.to_dict() for report in reports],
    }
    _write_json(args.report, payload)
    print(f"wrote {args.report}")
    if args.report_md:
        text = comparison_markdown(reports)
        path = _prepare_output(args.report_md)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path}")
    for report in reports:
        print(_summary(report))
    return 0


def _cmd_sources(_args: argparse.Namespace) -> int:
    for source in KNOWN_SOURCES.values():
        print(
            f"{source.name}\t{source.licence}\tdim {source.typical_dim}\t{source.url}"
        )
        print(source.attribution)
    return 0


def _cmd_fixture(args: argparse.Namespace) -> int:
    output = _prepare_output(args.output)
    write_fixture(output, n=args.n, d=args.dim, task=args.task, seed=args.seed)
    print(f"wrote {output}")
    return 0


def _load(args: argparse.Namespace) -> EmbeddingTable:
    return load_embeddings(
        args.embeddings,
        labels_path=args.labels,
        **_load_kwargs(args),
    )


class _LoadKwargs(TypedDict):
    embedding_col: str
    embedding_prefix: str | None
    label_col: str | None
    x_col: str | None
    y_col: str | None
    id_col: str | None
    block_col: str | None
    source: str | None
    embedding_col_explicit: bool


class _FitKwargs(TypedDict):
    head: str
    task: str | None
    cv: str
    n_splits: int
    block_size: float | None
    buffer: float
    assignment: str
    calibrate: str | None
    scale: bool
    seed: int
    head_params: dict[str, Any]


def _load_kwargs(args: argparse.Namespace) -> _LoadKwargs:
    return {
        "embedding_col": args.embedding_col or "embedding",
        "embedding_prefix": args.embedding_prefix,
        "label_col": args.label_col,
        "x_col": args.x_col,
        "y_col": args.y_col,
        "id_col": args.id_col,
        "block_col": args.block_col,
        "source": args.source,
        "embedding_col_explicit": args.embedding_col is not None,
    }


def _fit_kwargs(args: argparse.Namespace) -> _FitKwargs:
    return {
        "head": args.head,
        "task": args.task,
        "cv": args.cv,
        "n_splits": args.n_splits,
        "block_size": args.block_size,
        "buffer": args.buffer,
        "assignment": args.assignment,
        "calibrate": args.calibrate,
        "scale": args.scale,
        "seed": args.seed,
        "head_params": _head_params(args),
    }


def _head_params(args: argparse.Namespace) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if args.n_neighbors is not None:
        params["n_neighbors"] = args.n_neighbors
    if args.hidden_layer_sizes:
        params["hidden_layer_sizes"] = _hidden(args.hidden_layer_sizes)
    if args.alpha is not None:
        params["alpha"] = args.alpha
    if args.max_iter is not None:
        params["max_iter"] = args.max_iter
    if args.C is not None:
        params["C"] = args.C
    if args.metric is not None:
        params["metric"] = args.metric
    if args.weights is not None:
        params["weights"] = args.weights
    if args.activation is not None:
        params["activation"] = args.activation
    return params


def _hidden(text: str) -> tuple[int, ...]:
    try:
        sizes = tuple(int(part) for part in text.split(",") if part.strip())
    except ValueError as exc:
        raise ValueError(
            "--hidden-layer-sizes must be positive integers, for example 32 or 64,32"
        ) from exc
    if not sizes or any(size <= 0 for size in sizes):
        raise ValueError(
            "--hidden-layer-sizes must be positive integers, for example 32 or 64,32"
        )
    return sizes


def _write_report(report: ProbeReport, json_path: str | None, markdown_path: str | None) -> None:
    if json_path:
        _write_json(json_path, report.to_dict())
        print(f"wrote {json_path}")
    if markdown_path:
        path = _prepare_output(markdown_path)
        path.write_text(report.to_markdown(), encoding="utf-8")
        print(f"wrote {path}")


def _write_json(path: str, payload: Mapping[str, object]) -> None:
    file = _prepare_output(path)
    file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _prepare_output(path: str) -> Path:
    file = Path(path)
    if file.parent and str(file.parent) not in {"", "."}:
        file.parent.mkdir(parents=True, exist_ok=True)
    return file


def _summary(report: ProbeReport) -> str:
    source = report.source or "unnamed"
    parts = [source, report.head, report.task, report.cv]
    if report.cv == "spatial-blocks" and report.n_blocks is not None:
        parts.append(f"blocks={report.n_blocks}")
    for key in ("accuracy", "f1_macro", "roc_auc", "ece", "rmse", "mae", "r2"):
        value = report.metrics_pooled.get(key)
        if isinstance(value, float):
            parts.append(f"{key}={value:.3f}")
    return " ".join(parts)
