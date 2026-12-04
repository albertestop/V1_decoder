# Channel-2 outlier PCA comparison

Compare the trace-level PCA variability explained for a neural-autoencoder
run's channel-2 (CSV `token == 2`) outlier trial/neuron pairs against all PCA
trial/neuron pairs.

Run from the repository root:

```bash
python3 tests/plots/pca_outlier_variability/analyze_channel2_outlier_pca.py 297
```

The results are written to `tests/plots/pca_outlier_variability/results/run_297/`:

- `aggregate_pca_variability_comparison.csv` and `.png`: mean variability
  explained at 8, 32, and 128 components for outlier trial-neurons, neurons
  containing an outlier trial (equal weight), and the global population mean.
- `channel2_outlier_trial_neuron_pairs.csv`: every selected outlier pair and
  its PCA values.
- `per_outlier_neuron_summary.csv` and `.png`: the requested per-neuron mean
  across the trials where that neuron was a channel-2 outlier.  The CSV also
  includes the neuron's all-trials mean as a reference.
- `summary.json`: inputs, selection rule, counts, and aggregate values.

The script uses the precomputed PCA output in
`tests/pca_recording_evolution/output/`.  Create or refresh that output first
with `tests/pca_recording_evolution/fit_recording_pca.py` if it is missing.
