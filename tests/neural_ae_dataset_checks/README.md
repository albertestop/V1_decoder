# Neural autoencoder dataset checks

Set `MODEL` to a training run directory and `DATASET` to a dataset directory in
`run_checks.py`, or pass them on the command line:

```bash
python tests/neural_ae_dataset_checks/run_checks.py \
  --model outputs/neural_autoencoder/run_193 \
  --dataset /home/albertestop/data/processed_data/tba/DATASET_NAME --device cpu
```

The run must contain `model.pt`, `config.toml`, and `val_indices.json` (and
ideally `summary.json` and `history.json`). The dataset must have the same
model-compatible dimensions and the usual `data/` files and trial map. Results
are written to `tests/neural_ae_dataset_checks/results/MODEL_NAME/DATASET_NAME/`.
Rerunning the same pair overwrites matching files; use a different folder name
if earlier results must be kept.

Set `USE_ORIGINAL_VALIDATION_SPLIT` in the script to `True` or `False`, or
override it with `--use-original-validation-split` or
`--no-use-original-validation-split`. When enabled, the script reuses the
run's saved validation indices if the selected dataset shape matches the
original run's `summary.json` shape; otherwise it selects a new split. If the
summary has no shape, it loads the original dataset to check. Saved indices
must also correspond to complete trials in the selected dataset. Matching
shapes do not establish that rows represent the same trials: check that the
row ordering is appropriate before reusing a split on another dataset.

New splits use the run's data configuration and the specified seed. The
indices, trial IDs, paths, seed and metrics are recorded in the output. The checks include sample
reconstruction tensors, reconstruction and training-history plots, validation
error statistics, and high-MAE trial plots. Training-history plots reflect the
original run, not the new evaluation. If history is missing, validation plots
and the remaining checks are still produced, but history and training
reconstruction plots are unavailable.
