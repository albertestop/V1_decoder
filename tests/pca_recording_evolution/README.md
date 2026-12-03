# PCA of ID-aligned recording evolutions

This analysis fits PCA to the target recording token (token `2`) of
`2025-07-04_04_ESPM154_vol_000_subset_1024_target_random_order`.

The dataset is in random neuron-token order on every training instance.  Before
PCA, the analysis reconstructs each population vector by sorting token `0`
(neuron ID), exactly so that a column represents the same neuron at every
training instance.  It then stacks all training instances from all trials:

```text
PCA samples  = (trial, training instance within that trial)
PCA features = neuron IDs
PCA values   = target token 2 (recording amplitude)
```

Equivalently, this is your activity matrix with shape
`(1024 neurons, number_of_trials * 94)` transposed. PCA libraries conventionally
use samples by features, so the script uses `(number_of_trials * 94, 1024)`.
It fits and saves only the first 128 global components: the largest number
needed for the requested 8/32/128 comparisons.

This population-PCA definition is intentional: each trial has 94 instances,
so PCA of individual neuron time traces could have at most 94 components and
cannot evaluate 128 components.

For a selected `(trial, neuron)` pair, reported explained variability is the
trace-level coefficient of determination:

`1 - sum((recording - PCA reconstruction)^2) / sum((recording - trace mean)^2)`.

The PCA is centered with the global per-neuron mean.  Consequently, an
individual trace can have a negative score when its reconstruction is worse
than its own constant-mean baseline; this is retained rather than clipped.

## Run

From the repository root:

```bash
python3 tests/pca_recording_evolution/fit_recording_pca.py
```

To choose a particular neuron ID and trial-map key (for example `467` and
`66`) after fitting:

```bash
python3 tests/pca_recording_evolution/query_trial_neuron_variance.py \
  --neuron-id 467 --trial 66
```

Use `--trial-id 00504` instead when selecting by the experimental trial ID.
`--list-neurons` and `--list-trials` show the accepted values.

## Outputs

`output/` is created automatically and is ignored by Git except for its
placeholder file.

- `pca_recording_model.npz`: global mean and the first 128 PCA components,
  plus global
  explained-variance ratios, and ID/trial metadata.
- `variance_explained_by_trial_neuron.npz`: trace-level results for every
  `(trial, neuron)` pair at 8, 32, and 128 components.
- `mean_variability_explained_by_trial_neuron.csv`: the same results in a
  directly readable table: one row per experimental-trial/neuron pair and
  columns for 8, 32, and 128 components.
- `global_pca_summary.csv`: global explained and cumulative explained variance
  for every saved component.
- `run_summary.json`: dataset dimensions and analysis definition.
- `queries/`: one JSON and one reconstruction plot for each query.
