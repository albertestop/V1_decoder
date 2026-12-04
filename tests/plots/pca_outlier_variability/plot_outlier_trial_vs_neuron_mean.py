#!/usr/bin/env python3
"""Plot each channel-2 outlier trial/neuron against that neuron's all-trials PCA mean."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PCA_DIR = ROOT / "tests" / "pca_recording_evolution" / "output"
RESULTS = Path(__file__).resolve().parent / "results"
COUNTS = (8, 32, 128)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=int)
    parser.add_argument("--pca-dir", type=Path, default=PCA_DIR)
    parser.add_argument("--outlier-csv", type=Path)
    parser.add_argument("--results-root", type=Path, default=RESULTS)
    return parser.parse_args()


def main():
    args = arguments()
    source_csv = args.outlier_csv or (ROOT / "outputs" / "neural_autoencoder" / f"run_{args.run}" / "high_mae_trial_plots" / "all_trial_outliers.csv")
    if not source_csv.is_file():
        raise FileNotFoundError(f"Outlier CSV not found: {source_csv}")
    with source_csv.open(newline="", encoding="utf-8") as handle:
        pairs = {}
        for row in csv.DictReader(handle):
            if row["token"].strip() == "2":
                pairs.setdefault((row["trial_map_key"].strip(), int(row["neuron_id"])), row)
    if not pairs:
        raise ValueError(f"No channel-2 outliers in {source_csv}")

    data = np.load(args.pca_dir / "variance_explained_by_trial_neuron.npz")
    counts = np.asarray(data["component_counts"], dtype=int)
    if tuple(counts) != COUNTS:
        raise ValueError(f"Expected components {COUNTS}, found {tuple(counts)}")
    explained = np.asarray(data["explained_variability"], dtype=float)
    trial_keys = np.asarray(data["trial_map_keys"]).astype(str)
    trial_ids = np.asarray(data["trial_ids"]).astype(str)
    neuron_ids = np.asarray(data["neuron_ids"], dtype=int)
    trial_pos = {key: i for i, key in enumerate(trial_keys)}
    neuron_pos = {int(key): i for i, key in enumerate(neuron_ids)}
    global_population_mean = np.nanmean(explained.reshape(-1, len(counts)), axis=0)

    output = args.results_root / f"run_{args.run}" / "outlier_trial_vs_neuron_all_trials"
    plots = output / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    report = []
    for (trial_key, neuron_id), row in sorted(pairs.items(), key=lambda item: (int(item[0][0]), item[0][1])):
        if trial_key not in trial_pos or neuron_id not in neuron_pos:
            raise ValueError(f"Pair ({trial_key}, {neuron_id}) absent from PCA data")
        ti, ni = trial_pos[trial_key], neuron_pos[neuron_id]
        outlier_values = explained[ti, ni]
        values = explained[:, ni, :]
        finite = np.isfinite(values)
        n = finite.sum(axis=0)
        neuron_mean = np.full(len(counts), np.nan)
        keep = n > 0
        neuron_mean[keep] = np.nansum(values[:, keep], axis=0) / n[keep]
        x = np.arange(3)
        fig, ax = plt.subplots(figsize=(8, 5.5))
        for j, count in enumerate(counts):
            ax.bar(
                x + (j - 1) * .23,
                [outlier_values[j], neuron_mean[j], global_population_mean[j]],
                .23,
                label=f"{count} PCs",
            )
        ax.set_xticks(
            x,
            [
                f"Outlier trial\n{trial_key} ({trial_ids[ti]})",
                "Neuron mean\n(all trials)",
                "Global population\nmean",
            ],
        )
        ax.set_ylabel("Trace variability explained (R2)")
        ax.set_title(f"Outlier trial vs. all-trials neuron mean: neuron {neuron_id}")
        ax.axhline(0, color="black", linewidth=.8)
        ax.legend(title="PCA reconstruction")
        fig.tight_layout()
        name = f"trial_{int(trial_key):03d}_neuron_{neuron_id}.png"
        fig.savefig(plots / name, dpi=180)
        plt.close(fig)
        record = {"trial_map_key": trial_key, "trial_id": trial_ids[ti], "neuron_id": neuron_id, "split": row.get("split", ""), "outlier_mae": row.get("mae", ""), "plot": f"plots/{name}"}
        for j, count in enumerate(counts):
            record[f"outlier_trial_variability_explained_{count}_components"] = outlier_values[j]
            record[f"neuron_all_trials_mean_variability_explained_{count}_components"] = neuron_mean[j]
            record[f"neuron_all_trials_finite_score_count_{count}_components"] = int(n[j])
            record[f"global_population_mean_variability_explained_{count}_components"] = global_population_mean[j]
        report.append(record)
    with (output / "outlier_trial_vs_neuron_all_trials.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    (output / "summary.json").write_text(json.dumps({"run": args.run, "outlier_csv": str(source_csv.resolve()), "comparison": "Each channel-2 outlier trial/neuron PCA score versus its all-trials neuron mean and the global PCA-population mean.", "component_counts": counts.tolist(), "global_population_mean": {str(count): float(value) for count, value in zip(counts, global_population_mean)}, "outlier_trial_neuron_pair_count": len(report)}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(report)} comparisons to {output}")


if __name__ == "__main__":
    main()
