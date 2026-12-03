#!/usr/bin/env python3
"""Fit population PCA to ID-aligned target recording evolutions across trials."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import eigh


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = Path(
    "/home/albertestop/data/processed_data/tba/"
    "2025-07-04_04_ESPM154_vol_000_subset_1024_target_random_order"
)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "output"
REQUESTED_COMPONENTS = (8, 32, 128)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--max-components", type=int, default=max(REQUESTED_COMPONENTS),
        help="Number of leading global PCA components to save (default: 128).",
    )
    return parser.parse_args()


def sorted_trial_entries(trial_map: dict[str, dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    return sorted(trial_map.items(), key=lambda item: int(item[1].get("trial_index", item[0])))


def load_id_aligned_recordings(dataset_dir: Path) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Return all target recordings as [instance, neuron] plus trial metadata.

    Each source row is explicitly reordered by token 0.  This is necessary for
    the random-order dataset: source column position is not a stable neuron.
    """
    target_path = dataset_dir / "data" / "targets.npy"
    map_path = dataset_dir / "trial_dataset_map.json"
    if not target_path.is_file() or not map_path.is_file():
        raise FileNotFoundError("Expected data/targets.npy and trial_dataset_map.json in --dataset-dir")

    targets = np.load(target_path, allow_pickle=True)
    if targets.ndim != 3 or targets.shape[-1] < 3:
        raise ValueError("targets.npy must have shape [row, neuron, token] with token 2 recordings")
    trial_map = json.loads(map_path.read_text(encoding="utf-8"))
    entries = sorted_trial_entries(trial_map)
    if not entries:
        raise ValueError("trial_dataset_map.json contains no trials")

    first_ids = np.asarray(targets[0, :, 0], dtype=np.int64)
    neuron_ids = np.sort(first_ids)
    if len(np.unique(neuron_ids)) != len(neuron_ids):
        raise ValueError("The first dataset row contains duplicate neuron IDs")

    metadata: list[dict[str, Any]] = []
    total_rows = 0
    for map_key, info in entries:
        start, end = (int(value) for value in info["dataset_rows"].split(","))
        if not 0 <= start < end <= len(targets):
            raise ValueError(f"Trial {map_key} has invalid dataset row range {start},{end}")
        metadata.append(
            {
                "trial_map_key": str(map_key),
                "trial_id": str(info.get("trial_id", map_key)).rstrip("/"),
                "trial_index": int(info.get("trial_index", map_key)),
                "row_start": start,
                "row_end_exclusive": end,
                "stack_start": total_rows,
                "stack_end_exclusive": total_rows + end - start,
            }
        )
        total_rows += end - start

    recordings = np.empty((total_rows, len(neuron_ids)), dtype=np.float32)
    write_row = 0
    for row_index in range(len(targets)):
        row = np.asarray(targets[row_index])
        row_ids = np.asarray(row[:, 0], dtype=np.int64)
        order = np.argsort(row_ids)
        if not np.array_equal(row_ids[order], neuron_ids):
            raise ValueError(f"Dataset row {row_index} does not contain exactly the expected neuron IDs")
        recordings[write_row] = np.asarray(row[order, 2], dtype=np.float32)
        write_row += 1
    del targets
    return recordings, neuron_ids, metadata


def fit_pca(recordings: np.ndarray, max_components: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit centered PCA with an eigendecomposition of the feature Gram matrix."""
    if max_components < max(REQUESTED_COMPONENTS):
        raise ValueError(f"--max-components must be at least {max(REQUESTED_COMPONENTS)}")
    centered = recordings.astype(np.float64) - recordings.mean(axis=0, dtype=np.float64)
    max_possible = min(centered.shape)
    if max_components > max_possible:
        raise ValueError(
            f"Requested {max_components} components, but PCA is limited to {max_possible} "
            f"by {centered.shape[0]} samples and {centered.shape[1]} features"
        )
    gram = centered.T @ centered
    # Request exactly the leading eigenpairs; no components beyond max_components
    # are calculated or saved.
    first_requested_index = gram.shape[0] - max_components
    eigenvalues, eigenvectors = eigh(
        gram,
        subset_by_index=(first_requested_index, gram.shape[0] - 1),
        check_finite=False,
    )
    eigenvalues = np.maximum(eigenvalues[::-1], 0.0)
    components = eigenvectors[:, ::-1].T
    explained_variance = eigenvalues / (len(centered) - 1)
    total_variance = float(np.sum(centered * centered) / (len(centered) - 1))
    explained_ratio = explained_variance / total_variance if total_variance else np.zeros_like(explained_variance)
    return recordings.mean(axis=0, dtype=np.float64), components, explained_variance, explained_ratio


def trace_explained_variability(
    recordings: np.ndarray, mean: np.ndarray, components: np.ndarray, metadata: list[dict[str, Any]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate per-trial/per-neuron trace R² for 8, 32, and 128 components."""
    centered = recordings.astype(np.float64) - mean
    scores = centered @ components.T
    component_counts = np.asarray(REQUESTED_COMPONENTS, dtype=np.int32)
    results = np.full((len(metadata), recordings.shape[1], len(component_counts)), np.nan, dtype=np.float32)
    total_ss = np.empty((len(metadata), recordings.shape[1]), dtype=np.float64)
    for trial_position, trial in enumerate(metadata):
        values = recordings[trial["stack_start"] : trial["stack_end_exclusive"]].astype(np.float64)
        total_ss[trial_position] = np.sum((values - values.mean(axis=0)) ** 2, axis=0)

    for result_position, count in enumerate(component_counts):
        reconstruction = scores[:, :count] @ components[:count] + mean
        for trial_position, trial in enumerate(metadata):
            begin, end = trial["stack_start"], trial["stack_end_exclusive"]
            residual_ss = np.sum((recordings[begin:end] - reconstruction[begin:end]) ** 2, axis=0)
            valid = total_ss[trial_position] > 0
            results[trial_position, valid, result_position] = (
                1.0 - residual_ss[valid] / total_ss[trial_position, valid]
            )
    return component_counts, results, total_ss.astype(np.float32)


def save_outputs(
    output_dir: Path,
    recordings: np.ndarray,
    neuron_ids: np.ndarray,
    metadata: list[dict[str, Any]],
    mean: np.ndarray,
    components: np.ndarray,
    explained_variance: np.ndarray,
    explained_ratio: np.ndarray,
    component_counts: np.ndarray,
    trace_results: np.ndarray,
    trace_total_ss: np.ndarray,
    dataset_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    trial_keys = np.asarray([item["trial_map_key"] for item in metadata])
    trial_ids = np.asarray([item["trial_id"] for item in metadata])
    trial_indices = np.asarray([item["trial_index"] for item in metadata], dtype=np.int32)
    stack_bounds = np.asarray([[item["stack_start"], item["stack_end_exclusive"]] for item in metadata], dtype=np.int32)
    np.savez_compressed(
        output_dir / "pca_recording_model.npz",
        mean=mean.astype(np.float32), components=components.astype(np.float32),
        explained_variance=explained_variance, explained_variance_ratio=explained_ratio,
        neuron_ids=neuron_ids, trial_map_keys=trial_keys, trial_ids=trial_ids,
        trial_indices=trial_indices, stack_bounds=stack_bounds,
    )
    np.savez_compressed(
        output_dir / "variance_explained_by_trial_neuron.npz",
        component_counts=component_counts, explained_variability=trace_results,
        trace_total_sum_squares=trace_total_ss, neuron_ids=neuron_ids,
        trial_map_keys=trial_keys, trial_ids=trial_ids, trial_indices=trial_indices,
    )
    with (output_dir / "mean_variability_explained_by_trial_neuron.csv").open(
        "w", newline="", encoding="utf-8"
    ) as fp:
        fields = ["trial_map_key", "trial_id", "trial_index", "neuron_id"] + [
            f"variability_explained_{count}_components" for count in component_counts
        ]
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for trial_position, trial in enumerate(metadata):
            for neuron_position, neuron_id in enumerate(neuron_ids):
                row = {
                    "trial_map_key": trial["trial_map_key"],
                    "trial_id": trial["trial_id"],
                    "trial_index": trial["trial_index"],
                    "neuron_id": int(neuron_id),
                }
                row.update({
                    f"variability_explained_{count}_components": trace_results[trial_position, neuron_position, count_position]
                    for count_position, count in enumerate(component_counts)
                })
                writer.writerow(row)
    with (output_dir / "global_pca_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=["component", "explained_variance", "explained_variance_ratio", "cumulative_explained_variance_ratio"])
        writer.writeheader()
        cumulative = 0.0
        for number, (variance, ratio) in enumerate(zip(explained_variance, explained_ratio), start=1):
            cumulative += float(ratio)
            writer.writerow({"component": number, "explained_variance": variance, "explained_variance_ratio": ratio, "cumulative_explained_variance_ratio": cumulative})
    summary = {
        "dataset_dir": str(dataset_dir.resolve()),
        "recording_source": "data/targets.npy token 2",
        "alignment": "Each row is reordered by token 0 (neuron ID) before PCA.",
        "pca_samples": "all (trial, training-instance) rows",
        "pca_features": "neuron IDs",
        "recordings_shape": list(recordings.shape),
        "trial_count": len(metadata),
        "neuron_count": len(neuron_ids),
        "saved_component_count": len(components),
        "reported_component_counts": component_counts.tolist(),
        "per_trial_neuron_metric": "1 - reconstruction_SSE / trace_mean_baseline_SST; NaN for constant traces",
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    recordings, neuron_ids, metadata = load_id_aligned_recordings(args.dataset_dir)
    mean, components, explained_variance, explained_ratio = fit_pca(recordings, args.max_components)
    component_counts, trace_results, trace_total_ss = trace_explained_variability(recordings, mean, components, metadata)
    save_outputs(args.output_dir, recordings, neuron_ids, metadata, mean, components, explained_variance, explained_ratio, component_counts, trace_results, trace_total_ss, args.dataset_dir)
    print(f"Saved PCA analysis for {len(metadata)} trials, {len(neuron_ids)} neurons, and {len(recordings)} instances to {args.output_dir}")


if __name__ == "__main__":
    main()
