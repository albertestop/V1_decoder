#!/usr/bin/env python3
"""Evaluate a saved neural autoencoder on a chosen dataset without training it."""
from __future__ import annotations

import argparse
import copy
import json
import logging
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tests'))

from recompute_neural_ae_run_diagnostics import build_saved_split_loaders, load_model_config, resolve_run_dir
from v1tovideo.neural_autoencoder import build_dataloaders, build_model_from_target, evaluate_autoencoder
from v1tovideo.neural_autoencoder.config_parser import parse_neural_ae_experiment_config
from v1tovideo.neural_autoencoder.data import build_dataset
from v1tovideo.neural_autoencoder.trainer_sc import (
    save_high_mae_trial_plots, save_reconstruction_artifacts,
    save_reconstruction_plots, save_validation_error_stats,
)

# Set these paths here, or supply --model and --dataset on the command line.
MODEL = ROOT / 'outputs/neural_autoencoder/run_193'
DATASET = Path('/home/albertestop/data/processed_data/tba/2025-07-04_04_ESPM154_vol_000_subset_1024_target_random_order')
USE_ORIGINAL_VALIDATION_SPLIT = True
OUTPUT_ROOT = Path(__file__).resolve().parent / 'results'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=MODEL, help='Training run directory containing model.pt and config.toml')
    parser.add_argument('--dataset', type=Path, default=DATASET, help='Dataset directory containing data/ and trial_dataset_map.json')
    parser.add_argument('--device', default=None, help='Evaluation device (default: saved run configuration)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--use-original-validation-split', action=argparse.BooleanOptionalAction,
                        default=USE_ORIGINAL_VALIDATION_SPLIT,
                        help='Reuse saved validation indices if dataset shapes match (default: %(default)s)')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s | %(message)s')
    run = resolve_run_dir(str(args.model), ROOT / 'outputs/neural_autoencoder')
    dataset_path = args.dataset.expanduser().resolve()
    if not dataset_path.is_dir():
        raise FileNotFoundError(f'Dataset directory does not exist: {dataset_path}')
    output = OUTPUT_ROOT / run.name / dataset_path.name
    output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    config = parse_neural_ae_experiment_config(run / 'config.toml')
    original_dataset = config.data.path.expanduser().resolve()
    use_saved = False
    if args.use_original_validation_split:
        summary_path = run / 'summary.json'
        original_shape = None
        if summary_path.is_file():
            with summary_path.open(encoding='utf-8') as fp:
                original_shape = json.load(fp).get('dataset_shape')
        if original_shape is None:
            if not original_dataset.is_dir():
                raise FileNotFoundError(
                    'Cannot verify the original dataset shape: summary.json has no dataset_shape '
                    f'and the original dataset is unavailable: {original_dataset}'
                )
            original_shape = build_dataset(copy.copy(config.data)).shape
        selected_config = copy.copy(config.data)
        selected_config.path = dataset_path
        selected_dataset = build_dataset(selected_config)
        selected_shape = selected_dataset.shape
        del selected_dataset
        use_saved = tuple(original_shape) == tuple(selected_shape)
        if not use_saved:
            logging.warning('Dataset shape %s differs from original shape %s; selecting a new split.',
                            selected_shape, original_shape)
    config.data.path = dataset_path
    if use_saved:
        train, val, dataset, dataset_map, val_trials = build_saved_split_loaders(config, run)
    else:
        train, val, dataset, dataset_map, val_trials = build_dataloaders(config.data)
    if not len(val.dataset) or not len(train.dataset) or not len(val_trials):
        raise ValueError('The selected split must contain training and validation trials')

    model_config = load_model_config(run, config.model)
    kwargs = dict(model_config.get('kwargs', {}))
    kwargs.setdefault('num_tokens', int(dataset.max_tokens))
    kwargs.setdefault('token_dim', int(dataset.token_dim))
    model = build_model_from_target(str(model_config['target']), kwargs=kwargs)
    state = torch.load(run / 'model.pt', map_location='cpu')
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    if isinstance(state, dict) and state and all(str(k).startswith('_orig_mod.') for k in state):
        state = {str(k).removeprefix('_orig_mod.'): v for k, v in state.items()}
    model.load_state_dict(state)
    device = args.device or config.train.device

    history = run / 'history.json'
    if history.is_file():
        shutil.copy2(history, output / 'history.json')
    elif (output / 'history.json').exists():
        raise FileExistsError(f'Remove stale history before running: {output / "history.json"}')
    val_indices = [int(i) for i in val.dataset.indices]
    (output / 'val_indices.json').write_text(json.dumps(val_indices, indent=2) + '\n')
    metrics = evaluate_autoencoder(model, val, device)
    summary = {
        'model_run': str(run), 'checkpoint': str(run / 'model.pt'),
        'dataset': str(dataset_path), 'input_array': str(dataset_path / 'data/responses.npy'),
        'dataset_shape': list(dataset.shape), 'model_config': model_config,
        'split': 'saved' if use_saved else 'new',
        'use_original_validation_split_requested': args.use_original_validation_split, 'seed': args.seed,
        'validation_trials': [int(i) for i in val_trials],
        'validation_samples': len(val_indices), 'device': device,
        'val_mse': metrics['mse'], 'val_mae': metrics['mae'], 'val_loss': metrics['loss'],
    }
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    save_reconstruction_artifacts(model, next(iter(val)), output, device, prefix='val_sample')
    try:
        save_reconstruction_plots(model, output, dataset, dataset_map, val_trials, config.data, device)
    except FileNotFoundError:
        if history.is_file():
            raise
        logging.warning('No training history: loss plots and training reconstruction plots are unavailable.')
    save_validation_error_stats(model, val, output, device)
    save_high_mae_trial_plots(model=model, val_dataset=val.dataset, train_dataset=train.dataset,
                              dataset_dir=dataset_path, output_dir=output, device=device,
                              weight_time=config.train.loss_weight_time)
    logging.info('Results saved to %s', output)


if __name__ == '__main__':
    main()
