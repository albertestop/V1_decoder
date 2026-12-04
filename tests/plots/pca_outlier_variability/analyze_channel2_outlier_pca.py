#!/usr/bin/env python3
"""Compare PCA reconstruction variability for a run's channel-2 outliers.

The PCA analysis in ``tests/pca_recording_evolution`` contains one trace-level
variability-explained score per (trial, neuron) pair.  This script selects the
unique pairs reported as token/channel 2 outliers for a neural-autoencoder run
and compares them with the entire PCA population.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PCA_DIR = REPO_ROOT / "tests" / "pca_recording_evolution" / "output"
DEFAULT_RESULTS_ROOT = Path(__file__).resolve().parent / "results"
COMPONENT_COUNTS = (8, 32, 128)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=int, help="Neural-autoencoder run number, e.g. 297.")
    parser.add_argument(
        "--pca-dir", type=Path, default=DEFAULT_PCA_DIR,
        help="Directory containing variance_explained_by_trial_neuron.npz.",
    )
    parser.add_argument(
        "--outlier-csv", type=Path,
        help="Override the default run_X/high_mae_trial_plots/all_trial_outliers.csv path.",
    )
    parser.add_argument(
        "--results-root", type=Path, default=DEFAULT_RESULTS_ROOT,
        help="Parent directory for generated run_XXX result folders.",
    )
    return parser.parse_args()


def nan_summary(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return mean and finite-observation count along axis 0."""
    finite = np.isfinite(values)
    counts = finite.sum(axis=0).astype(int)
    means = np.full(values.shape[1], np.nan, dtype=float)
    valid_columns = counts > 0
    if np.any(valid_columns):
        means[valid_columns] = np.nansum(values[:, valid_columns], axis=0) / counts[valid_columns]
    return means, counts


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def outlier_pairs(csv_path: Path) -> list[dict[str, object]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Outlier CSV not found: {csv_path}")
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        expected = {"token", "trial_map_key", "neuron_id"}
        absent = expected - set(reader.fieldnames or [])
        if absent:
            raise ValueError(f"{csv_path} is missing columns: {', '.join(sorted(absent))}")
        pairs: dict[tuple[str, int], dict[str, object]] = {}
        for row in reader:
            # In this run diagnostic CSV, token 2 is the recording-amplitude
            # channel (referred to as channel 2 in this analysis).
            if str(row["token"]).strip() != "2":
                continue
            key = (str(row["trial_map_key"]).strip(), int(row["neuron_id"]))
            pairs.setdefault(key, row)
    if not pairs:
        raise ValueError(f"No channel-2 (token == 2) outliers found in {csv_path}")
    return list(pairs.values())


def component_columns(component_counts: np.ndarray) -> list[str]:
    return [f"variability_explained_{int(count)}_components" for count in component_counts]


def make_summary_plot(output_path: Path, labels: list[str], values: np.ndarray, component_counts: np.ndarray) -> None:
    x = np.arange(len(labels))
    width = 0.23
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for position, count in enumerate(component_counts):
        ax.bar(x + (position - 1) * width, values[:, position], width, label=f"{count} PCs")
    ax.set_xticks(x, labels, rotation=12, ha="right")
    ax.set_ylabel("Mean trace variability explained (R²)")
    ax.set_title("PCA variability: channel-2 outlier pairs vs. reference populations")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend(title="PCA reconstruction")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def make_neuron_plot(output_path: Path, neuron_ids: list[int], values: np.ndarray, component_counts: np.ndarray) -> None:
    fig, axes = plt.subplots(len(component_counts), 1, figsize=(12, max(4, 2.8 * len(component_counts))), sharex=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(neuron_ids))
    for axis, count_position in zip(axes, range(len(component_counts))):
        axis.bar(x, values[:, count_position], color="#4477AA")
        axis.axhline(0, color="black", linewidth=0.7)
        axis.set_ylabel(f"{component_counts[count_position]} PCs\nmean R²")
    axes[-1].set_xticks(x, [str(neuron_id) for neuron_id in neuron_ids], rotation=90)
    axes[-1].set_xlabel("Neuron ID (mean across its channel-2 outlier trials)")
    fig.suptitle("PCA variability explained for neurons with channel-2 outliers", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    outlier_csv = args.outlier_csv or (
        REPO_ROOT / "outputs" / "neural_autoencoder" / f"run_{args.run}" /
        "high_mae_trial_plots" / "all_trial_outliers.csv"
    )
    result_dir = args.results_root / f"run_{args.run}"
    result_dir.mkdir(parents=True, exist_ok=True)

    pca_path = args.pca_dir / "variance_explained_by_trial_neuron.npz"
    if not pca_path.is_file():
        raise FileNotFoundError(f"PCA results not found: {pca_path}")
    pca = np.load(pca_path)
    component_counts = np.asarray(pca["component_counts"], dtype=int)
    if tuple(component_counts.tolist()) != COMPONENT_COUNTS:
        raise ValueError(f"Expected PCA components {COMPONENT_COUNTS}; found {tuple(component_counts.tolist())}")
    explained = np.asarray(pca["explained_variability"], dtype=float)
    trial_keys = np.asarray(pca["trial_map_keys"]).astype(str)
    trial_ids = np.asarray(pca["trial_ids"]).astype(str)
    neuron_ids = np.asarray(pca["neuron_ids"], dtype=int)
    if explained.shape != (len(trial_keys), len(neuron_ids), len(component_counts)):
        raise ValueError("PCA result dimensions do not match its trial/neuron/component metadata")

    trial_positions = {key: position for position, key in enumerate(trial_keys)}
    neuron_positions = {int(neuron_id): position for position, neuron_id in enumerate(neuron_ids)}
    selected = outlier_pairs(outlier_csv)
    missing = [
        (str(row["trial_map_key"]), int(row["neuron_id"])) for row in selected
        if str(row["trial_map_key"]) not in trial_positions or int(row["neuron_id"]) not in neuron_positions
    ]
    if missing:
        preview = ", ".join(f"({trial}, {neuron})" for trial, neuron in missing[:8])
        raise ValueError(f"{len(missing)} outlier pairs are absent from PCA results, e.g. {preview}")

    selected.sort(key=lambda row: (int(row["trial_map_key"]), int(row["neuron_id"])))
    pair_values = np.asarray([
        explained[trial_positions[str(row["trial_map_key"])], neuron_positions[int(row["neuron_id"])]]
        for row in selected
    ])
    all_values = explained.reshape(-1, len(component_counts))
    pair_means, pair_counts = nan_summary(pair_values)
    all_means, all_counts = nan_summary(all_values)

    # One row per affected neuron: its mean over only the trial(s) in which it
    # was a channel-2 outlier.  An all-trials mean is included as a useful
    # within-neuron reference, but is not substituted for the requested result.
    by_neuron: dict[int, list[int]] = {}
    for pair_position, row in enumerate(selected):
        by_neuron.setdefault(int(row["neuron_id"]), []).append(pair_position)
    neuron_rows: list[dict[str, object]] = []
    neuron_outlier_means: list[np.ndarray] = []
    for neuron_id in sorted(by_neuron):
        positions = by_neuron[neuron_id]
        outlier_mean, outlier_count = nan_summary(pair_values[positions])
        all_trial_mean, all_trial_count = nan_summary(explained[:, neuron_positions[neuron_id], :])
        neuron_outlier_means.append(outlier_mean)
        row: dict[str, object] = {
            "neuron_id": neuron_id,
            "channel2_outlier_trial_count": len(positions),
            "outlier_pair_count_with_finite_score": int(outlier_count.min()),
            "all_trial_count_with_finite_score": int(all_trial_count.min()),
        }
        for position, count in enumerate(component_counts):
            row[f"mean_outlier_trial_variability_explained_{count}_components"] = outlier_mean[position]
            row[f"mean_all_trial_variability_explained_{count}_components"] = all_trial_mean[position]
        neuron_rows.append(row)
    neuron_outlier_means_array = np.asarray(neuron_outlier_means)
    neuron_equal_means, neuron_equal_counts = nan_summary(neuron_outlier_means_array)

    metric_columns = component_columns(component_counts)
    pair_rows = []
    for row, values in zip(selected, pair_values):
        pair_row: dict[str, object] = {
            "trial_map_key": str(row["trial_map_key"]),
            "trial_id": trial_ids[trial_positions[str(row["trial_map_key"])]],
            "neuron_id": int(row["neuron_id"]),
            "split": row.get("split", ""),
            "outlier_mae": row.get("mae", ""),
        }
        pair_row.update(dict(zip(metric_columns, values)))
        pair_rows.append(pair_row)
    write_csv(
        result_dir / "channel2_outlier_trial_neuron_pairs.csv",
        ["trial_map_key", "trial_id", "neuron_id", "split", "outlier_mae"] + metric_columns,
        pair_rows,
    )
    neuron_fields = list(neuron_rows[0]) if neuron_rows else ["neuron_id"]
    write_csv(result_dir / "per_outlier_neuron_summary.csv", neuron_fields, neuron_rows)

    aggregate_rows = []
    aggregates = [
        ("channel2_outlier_trial_neuron_pairs", pair_means, pair_counts, len(selected)),
        ("all_trial_neuron_pairs", all_means, all_counts, len(all_values)),
        ("affected_neurons_equal_weight", neuron_equal_means, neuron_equal_counts, len(neuron_rows)),
    ]
    for label, means, counts, population_size in aggregates:
        aggregate_rows.append({
            "population": label,
            "population_size": population_size,
            **{f"mean_variability_explained_{count}_components": means[position] for position, count in enumerate(component_counts)},
            **{f"finite_scores_{count}_components": int(counts[position]) for position, count in enumerate(component_counts)},
        })
    aggregate_fields = list(aggregate_rows[0])
    write_csv(result_dir / "aggregate_pca_variability_comparison.csv", aggregate_fields, aggregate_rows)

    make_summary_plot(
        result_dir / "aggregate_pca_variability_comparison.png",
        ["Outlier\ntrial-neurons", "Neurons containing\nan outlier trial", "Global population\nmean"],
        np.vstack([pair_means, neuron_equal_means, all_means]), component_counts,
    )
    make_neuron_plot(
        result_dir / "per_outlier_neuron_variability.png",
        [int(row["neuron_id"]) for row in neuron_rows], neuron_outlier_means_array, component_counts,
    )

    report = {
        "run": args.run,
        "outlier_csv": str(outlier_csv.resolve()),
        "pca_results": str(pca_path.resolve()),
        "selection": "Unique CSV rows with token == 2 (channel 2), matched by trial_map_key and neuron_id.",
        "metric": "Trace-level PCA variability explained: 1 - reconstruction_SSE / trace_mean_baseline_SST.",
        "component_counts": component_counts.tolist(),
        "channel2_outlier_pair_count": len(selected),
        "affected_neuron_count": len(neuron_rows),
        "aggregate_results": aggregate_rows,
        "files": {
            "aggregate_csv": "aggregate_pca_variability_comparison.csv",
            "outlier_pairs_csv": "channel2_outlier_trial_neuron_pairs.csv",
            "per_neuron_csv": "per_outlier_neuron_summary.csv",
            "aggregate_plot": "aggregate_pca_variability_comparison.png",
            "per_neuron_plot": "per_outlier_neuron_variability.png",
        },
    }
    (result_dir / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved channel-2 PCA comparison for run {args.run} to {result_dir}")
    print(f"Selected {len(selected)} outlier trial-neuron pairs across {len(neuron_rows)} neurons.")


if __name__ == "__main__":
    main()
