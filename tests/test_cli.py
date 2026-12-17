"""CLI fit, predict, evaluate, compare, and help."""

import json
import subprocess
import sys

from embed_head.cli import main
from embed_head.io import write_embeddings
from embed_head.synthetic import make_table, write_fixture


def test_help_smoke() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "embed_head", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "fit" in completed.stdout
    assert "spatial" in completed.stdout
    for command in ("fit", "predict", "evaluate", "compare", "sources"):
        help_run = subprocess.run(
            [sys.executable, "-m", "embed_head", command, "--help"],
            check=True,
            capture_output=True,
            text=True,
        )
        assert help_run.returncode == 0


def test_fit_predict_evaluate(tmp_path) -> None:
    embeddings = tmp_path / "samples.parquet"
    write_fixture(embeddings, n=144, d=6, seed=0)
    model = tmp_path / "model.npz"
    report = tmp_path / "report.json"
    markdown = tmp_path / "report.md"
    status = main(
        [
            "fit",
            "--embeddings",
            str(embeddings),
            "--head",
            "logistic",
            "--cv",
            "spatial-blocks",
            "--n-splits",
            "3",
            "--block-size",
            "250",
            "--calibrate",
            "none",
            "--model",
            str(model),
            "--report",
            str(report),
            "--report-md",
            str(markdown),
        ]
    )
    assert status == 0
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["head"] == "logistic"
    assert payload["synthetic"] is True
    assert payload["metrics_pooled"]["accuracy"] > 0.7
    assert "spatial-blocks" in markdown.read_text(encoding="utf-8")

    predictions = tmp_path / "predictions.parquet"
    assert (
        main(
            [
                "predict",
                "--embeddings",
                str(embeddings),
                "--model",
                str(model),
                "--output",
                str(predictions),
            ]
        )
        == 0
    )
    assert predictions.is_file()

    heldout = tmp_path / "heldout.parquet"
    write_fixture(heldout, n=64, d=6, seed=1)
    metrics = tmp_path / "eval.json"
    assert (
        main(
            [
                "evaluate",
                "--embeddings",
                str(heldout),
                "--model",
                str(model),
                "--report",
                str(metrics),
            ]
        )
        == 0
    )
    assert "accuracy" in json.loads(metrics.read_text(encoding="utf-8"))["metrics"]


def test_compare_sources_and_fixture(tmp_path, capsys) -> None:
    left = tmp_path / "left.parquet"
    right = tmp_path / "right.parquet"
    write_fixture(left, n=81, d=4, seed=0, source="tessera")
    # The second table is still synthetic, renamed for the comparison row.
    table = make_table(n=81, d=4, seed=1, noise=0.8)
    write_embeddings(table, right)
    report = tmp_path / "comparison.json"
    markdown = tmp_path / "comparison.md"
    status = main(
        [
            "compare",
            "--embeddings",
            str(left),
            str(right),
            "--names",
            "tessera",
            "alphaearth",
            "--head",
            "ridge",
            "--cv",
            "spatial-blocks",
            "--n-splits",
            "3",
            "--block-size",
            "340",
            "--calibrate",
            "none",
            "--report",
            str(report),
            "--report-md",
            str(markdown),
        ]
    )
    assert status == 0
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert [row["source"] for row in payload["rows"]] == ["tessera", "alphaearth"]
    assert payload["rows"][0]["licence"] == "CC0-1.0"
    assert payload["rows"][1]["licence"] == "CC-BY-4.0"
    assert "Google and Google DeepMind" in payload["rows"][1]["attribution"]
    text = markdown.read_text(encoding="utf-8")
    assert "tessera" in text and "alphaearth" in text

    assert main(["sources"]) == 0
    printed = capsys.readouterr().out
    assert "CC0-1.0" in printed
    assert "CC-BY-4.0" in printed
    assert "dim 1024" in printed

    fixture = tmp_path / "demo.parquet"
    assert main(["fixture", "--output", str(fixture), "--n", "36", "--dim", "4"]) == 0
    assert fixture.is_file()


def test_missing_file_is_a_usage_error(tmp_path) -> None:
    status = main(
        [
            "fit",
            "--embeddings",
            str(tmp_path / "missing.parquet"),
            "--head",
            "logistic",
            "--model",
            str(tmp_path / "model.npz"),
        ]
    )
    assert status == 2


def test_unknown_parameter_for_head(tmp_path) -> None:
    embeddings = tmp_path / "samples.parquet"
    write_fixture(embeddings, n=36, d=4, seed=0)
    status = main(
        [
            "fit",
            "--embeddings",
            str(embeddings),
            "--head",
            "logistic",
            "--n-neighbors",
            "3",
            "--cv",
            "none",
            "--calibrate",
            "none",
            "--model",
            str(tmp_path / "model.npz"),
        ]
    )
    assert status == 2
