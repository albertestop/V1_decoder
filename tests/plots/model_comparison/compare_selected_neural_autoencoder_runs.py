#!/usr/bin/env python3
"""Plot compression comparisons for parameter sets selected by run number.

Set ``RUNS`` to one or more reference run numbers.  For each reference run,
the script finds runs whose configuration matches it using the same comparison
criteria as ``tests/compare_neural_autoencoder_compression``.  It retains only
runs with ``latent_num_tokens`` no greater than the reference run's value.

Example:
    python tests/plots/model_comparison/compare_selected_neural_autoencoder_runs.py
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

try:
    import tomllib
except ModuleNotFoundError as error:  # pragma: no cover - Python < 3.11 only
    raise SystemExit("Python 3.11 or later is required (tomllib is unavailable).") from error


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUNS_DIRECTORY = PROJECT_ROOT / "outputs" / "neural_autoencoder"
DEFAULT_OUTPUT_DIRECTORY = Path(__file__).resolve().parent / "results"

# Edit these settings to choose the reference runs and shared plot title.
RUNS = [230, 285, 296, 294]
PLOT_TITLE = "Neural autoencoder model comparison"


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def load_config(path: Path) -> dict[str, Any]:
    with path.open("rb") as file:
        return tomllib.load(file)


def parameter_set(config: dict[str, Any]) -> dict[str, Any]:
    """Return fields used to decide whether two runs are comparable."""
    parameters = copy.deepcopy(config)
    parameters.get("custom_model", {}).pop("latent_num_tokens", None)
    parameters.get("train", {}).pop("epochs", None)
    parameters.get("train", {}).pop("device", None)
    parameters.get("data", {}).pop("val_trial_selection", None)
    parameters.get("data", {}).pop("data_root_path", None)
    parameters.get("output", {}).pop("dir", None)
    return parameters


def canonical_config(config: dict[str, Any]) -> str:
    return json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)


def read_outlier_counts(path: Path) -> dict[str, float]:
    if not path.is_file():
        return {}
    counts: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        token, value = line.split(":", maxsplit=1)
        try:
            counts[token.strip()] = float(value.strip())
        except ValueError:
            continue
    return counts


def run_number(run_directory: Path) -> int | str:
    suffix = run_directory.name.removeprefix("run_")
    return int(suffix) if suffix.isdigit() else suffix


def run_sort_key(run_directory: Path) -> tuple[int, int | str]:
    identifier = run_number(run_directory)
    return (0, identifier) if isinstance(identifier, int) else (1, identifier)


def inspect_run(run_directory: Path) -> dict[str, Any] | None:
    config_path = run_directory / "config.toml"
    stats_path = run_directory / "validation_error_stats.json"
    summary_path = run_directory / "summary.json"
    if not all(path.is_file() for path in (config_path, stats_path, summary_path)):
        return None

    config = load_config(config_path)
    latent_num_tokens = config.get("custom_model", {}).get("latent_num_tokens")
    latent_dim = config.get("custom_model", {}).get("latent_dim")
    dataset_shape = load_json(summary_path).get("dataset_shape")
    if latent_num_tokens is None or latent_dim is None or not isinstance(dataset_shape, list) or len(dataset_shape) < 2:
        return None
    try:
        validation_stats = load_json(stats_path)
        token_1_error = float(validation_stats["token_1"]["pred_global_distance_to_target"])
        token_2_error = float(validation_stats["token_2"]["pred_global_distance_to_target"])
        input_neurons = int(dataset_shape[1])
        latent_dim = int(latent_dim)
        compression_fraction = latent_dim * int(latent_num_tokens) / (input_neurons * 3)
    except (KeyError, TypeError, ValueError):
        return None

    outliers = read_outlier_counts(run_directory / "high_mae_trial_plots" / "plot_counts.txt")
    return {
        "run": run_number(run_directory),
        "latent_num_tokens": int(latent_num_tokens),
        "latent_dim": latent_dim,
        "compression_fraction": compression_fraction,
        "input_neurons": input_neurons,
        "token_1_error": token_1_error,
        "token_1_outliers": outliers.get("token_1"),
        "token_2_error": token_2_error,
        "token_2_outliers": outliers.get("token_2"),
        "parameters": parameter_set(config),
    }


def collect_runs(runs_directory: Path) -> list[dict[str, Any]]:
    records = []
    for run_directory in sorted(runs_directory.glob("run_*"), key=run_sort_key):
        if run_directory.is_dir():
            record = inspect_run(run_directory)
            if record is not None:
                records.append(record)
    return records


def mean_points(records: list[dict[str, Any]], metric: str) -> list[dict[str, float]]:
    """Average repeated runs at each compression fraction for one metric."""
    values_by_fraction: dict[float, list[float]] = defaultdict(list)
    for record in records:
        value = record[metric]
        if value is not None:
            values_by_fraction[float(record["compression_fraction"])].append(float(value))
    return [
        {"compression_fraction": fraction, metric: sum(values) / len(values)}
        for fraction, values in sorted(values_by_fraction.items())
    ]


def plot_metric(
    comparisons: list[tuple[dict[str, Any], list[dict[str, Any]]]],
    metric: str,
    ylabel: str,
    output_path: Path,
) -> None:
    """Plot one series per selected reference run on the same figure."""
    figure, axis = plt.subplots(figsize=(10, 6))
    for model_index, (reference, records) in enumerate(comparisons, start=1):
        points = mean_points(records, metric)
        if not points:
            continue
        axis.plot(
            [point["compression_fraction"] for point in points],
            [point[metric] for point in points],
            marker="o",
            markersize=7,
            linewidth=3.2,
            label=f"Model {model_index}",
        )
    axis.set_xlabel("Compression Fraction", fontsize=16)
    axis.set_ylabel(ylabel, fontsize=16)
    axis.set_title(f"{PLOT_TITLE} — {metric.replace('_', ' ').title()}", fontsize=19)
    axis.tick_params(axis="both", labelsize=14)
    axis.grid(True, alpha=0.3)
    if comparisons:
        axis.legend(fontsize=14)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)

def write_details(records: list[dict[str, Any]], reference: dict[str, Any], path: Path) -> None:
    lines = [
        f"Reference run: run_{reference['run']}",
        f"Maximum latent_num_tokens: {reference['latent_num_tokens']}",
        f"Input neurons: {reference['input_neurons']}",
        "",
        "Parameters are identical except for custom_model.latent_num_tokens, train.epochs, data.val_trial_selection, data.data_root_path, train.device, and output.dir.",
        "Outliers are absent when high_mae_trial_plots/plot_counts.txt does not exist.",
        "",
        "Parameters:",
        json.dumps(reference["parameters"], indent=2, sort_keys=True),
        "",
        "Runs:",
    ]
    for record in records:
        lines.append(
            "  run_{run}: LNT={latent_num_tokens}, token_1_error={token_1_error:.8g}, "
            "token_1_outliers={token_1_outliers}, token_2_error={token_2_error:.8g}, "
            "token_2_outliers={token_2_outliers}".format(**record)
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIRECTORY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    arguments = parser.parse_args()

    all_records = collect_runs(arguments.runs_dir)
    records_by_run = {record["run"]: record for record in all_records}
    comparisons: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for reference_run in RUNS:
        reference = records_by_run.get(reference_run)
        if reference is None:
            print(f"Skipping run_{reference_run}: required files or metrics are unavailable.")
            continue

        comparison_key = canonical_config(reference["parameters"])
        selected_records = [
            record
            for record in all_records
            if canonical_config(record["parameters"]) == comparison_key
            and record["input_neurons"] == reference["input_neurons"]
            and record["latent_num_tokens"] <= reference["latent_num_tokens"]
        ]
        selected_records.sort(key=lambda record: (record["latent_num_tokens"], record["run"]))
        comparisons.append((reference, selected_records))
        print(f"run_{reference_run}: compared {len(selected_records)} runs.")

    if not comparisons:
        print("No plots were written because none of the reference runs were available.")
        return

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    plot_metric(comparisons, "token_1_error", "Error", arguments.output_dir / "token_1_error_vs_lnt.png")
    plot_metric(comparisons, "token_1_outliers", "Outlier Number", arguments.output_dir / "token_1_outliers_vs_lnt.png")
    plot_metric(comparisons, "token_2_error", "Error", arguments.output_dir / "token_2_error_vs_lnt.png")
    plot_metric(comparisons, "token_2_outliers", "Outlier Number", arguments.output_dir / "token_2_outliers_vs_lnt.png")
    print(f"Wrote combined plots to: {arguments.output_dir}")


if __name__ == "__main__":
    main()
