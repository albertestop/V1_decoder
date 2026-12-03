#!/usr/bin/env python3
"""Report and plot PCA reconstruction variability for one neuron on one trial."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fit_recording_pca import DEFAULT_DATASET, DEFAULT_OUTPUT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neuron-id", type=int, help="Neuron ID from target token 0.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--trial", help="trial_dataset_map key, for example 66.")
    group.add_argument("--trial-id", help="Experimental trial ID, with or without a trailing slash.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--list-neurons", action="store_true")
    parser.add_argument("--list-trials", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_path = args.output_dir / "variance_explained_by_trial_neuron.npz"
    model_path = args.output_dir / "pca_recording_model.npz"
    if not result_path.is_file() or not model_path.is_file():
        raise FileNotFoundError("PCA outputs are missing. Run fit_recording_pca.py first.")
    result = np.load(result_path)
    neuron_ids = result["neuron_ids"]
    trial_keys = result["trial_map_keys"].astype(str)
    trial_ids = result["trial_ids"].astype(str)
    if args.list_neurons:
        print(" ".join(map(str, neuron_ids.tolist())))
        return
    if args.list_trials:
        for key, trial_id in zip(trial_keys, trial_ids):
            print(f"{key}\t{trial_id}")
        return
    if args.neuron_id is None or (args.trial is None and args.trial_id is None):
        raise ValueError("Provide --neuron-id and either --trial or --trial-id")
    neuron_matches = np.flatnonzero(neuron_ids == args.neuron_id)
    if len(neuron_matches) != 1:
        raise ValueError(f"Neuron ID {args.neuron_id} is not present; use --list-neurons")
    if args.trial is not None:
        trial_matches = np.flatnonzero(trial_keys == str(args.trial))
    else:
        trial_matches = np.flatnonzero(trial_ids == str(args.trial_id).rstrip("/"))
    if len(trial_matches) != 1:
        raise ValueError("Trial selection is not unique or absent; use --list-trials")
    neuron_position, trial_position = int(neuron_matches[0]), int(trial_matches[0])
    component_counts = result["component_counts"]
    explained = result["explained_variability"][trial_position, neuron_position]
    total_ss = float(result["trace_total_sum_squares"][trial_position, neuron_position])

    model = np.load(model_path)
    targets = np.load(args.dataset_dir / "data" / "targets.npy", allow_pickle=True)
    # Map the selected trial back to its source rows.
    trial_map = json.loads((args.dataset_dir / "trial_dataset_map.json").read_text(encoding="utf-8"))
    info = trial_map[trial_keys[trial_position]]
    start, end = (int(value) for value in info["dataset_rows"].split(","))
    population = np.empty((end - start, len(model["neuron_ids"])), dtype=np.float32)
    for offset, row_index in enumerate(range(start, end)):
        row = np.asarray(targets[row_index])
        order = np.argsort(np.asarray(row[:, 0], dtype=np.int64))
        sorted_ids = np.asarray(row[order, 0], dtype=np.int64)
        if not np.array_equal(sorted_ids, model["neuron_ids"]):
            raise ValueError(f"Source row {row_index} does not contain exactly the PCA model neuron IDs")
        population[offset] = np.asarray(row[order, 2], dtype=np.float32)
    del targets
    trace = population[:, neuron_position]
    centered = population - model["mean"]
    scores = centered @ model["components"].T

    query_dir = args.output_dir / "queries"
    query_dir.mkdir(parents=True, exist_ok=True)
    basename = f"trial_{trial_keys[trial_position]}_neuron_{args.neuron_id}"
    report = {
        "trial_map_key": str(trial_keys[trial_position]), "trial_id": str(trial_ids[trial_position]),
        "neuron_id": args.neuron_id, "trace_total_sum_squares": total_ss,
        "explained_variability": {str(count): None if not np.isfinite(value) else float(value) for count, value in zip(component_counts, explained)},
        "definition": "1 - reconstruction_SSE / trace_mean_baseline_SST",
    }
    (query_dir / f"{basename}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(trace, color="black", linewidth=2, label="Target recording")
    for count, value in zip(component_counts, explained):
        reconstruction = scores[:, :count] @ model["components"][:count] + model["mean"]
        label = f"{count} PCs (R²={value:.3f})" if np.isfinite(value) else f"{count} PCs (R² undefined)"
        ax.plot(reconstruction[:, neuron_position], linewidth=1.2, label=label)
    ax.set(xlabel="Training instance within trial", ylabel="Target token 2 recording", title=f"Trial {trial_keys[trial_position]} ({trial_ids[trial_position]}), neuron ID {args.neuron_id}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(query_dir / f"{basename}.png", dpi=160)
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
