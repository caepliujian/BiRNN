# Predictive Model Package

## Overview

This folder contains the code and released checkpoints for the molecular
property prediction models used in this work.

Two regression tasks are included:

- detonation velocity (`D`, unit: `m/s`)
- thermal decomposition temperature (`Td`, unit: `deg C`)

The implementation is based on a Directed Message Passing Neural Network
(DMPNN) using Chemprop.

This package supports:

- train/test dataset splitting
- 10-fold cross-validation training
- property prediction for new molecules
- metric evaluation using `MAE`, `RMSE`, and `R2`

## Directory Layout

- `Checkpoints/`
  - Released model packages for the final `D` and `Td` predictors.
- `data_core/`
  - Utilities for reading CSV files, generating RDKit-based features, and
    creating K-fold splits.
- `model_core/`
  - Local wrapper around the DMPNN model used by both training and inference.
- `training_core/`
  - Training loop, validation loop, and optimizer/scheduler helpers.
- `split_dataset_by_fps.py`
  - Creates FPS-based train/test splits.
- `split_dataset_randomly.py`
  - Creates random train/test splits.
- `train_model.py`
  - Main entry point for model training.
- `predict_properties.py`
  - Main entry point for prediction on external molecules.
- `evaluate_model_metrics.py`
  - Evaluates a trained model on labeled datasets.
- `training_config.yaml`
  - Example training configuration file.
- `requirements.txt`
  - Python dependency list.

## External Dataset Folder

The datasets are intentionally stored outside this code folder:

- `../DataSets/Property Dataset/`

The expected dataset organization is:

- `../DataSets/Property Dataset/DetonationVelocity/`
  - `detonation_velocity_full.csv`
  - `detonation_velocity_train_fps.csv`
  - `detonation_velocity_test_fps.csv`
- `../DataSets/Property Dataset/ThermalDecomposition/`
  - `thermal_decomposition_full.csv`
  - `thermal_decomposition_train_fps.csv`
  - `thermal_decomposition_test_fps.csv`

All CSV files are expected to contain a `smiles` column. Labeled datasets used
for training or evaluation must also contain the corresponding target column.

## Released Checkpoints

Two trained model packages are included.

### `Checkpoints/DetonationVelocity/best_model`

Released checkpoint for the `D` model. This folder contains:

- `model.pt`
- `scaler.pkl`
- `config.yaml`

### `Checkpoints/ThermalDecomposition/best_model`

Released checkpoint for the `Td` model. This folder contains:

- `model.pt`
- `scaler.pkl`
- `config.yaml`

## File Descriptions

### `split_dataset_by_fps.py`

Builds a train/test split using farthest point sampling (FPS) in molecular
fingerprint space. This script is intended for constructing a chemically
diverse held-out test set.

### `split_dataset_randomly.py`

Builds a train/test split using random sampling with a fixed seed and a user
defined test ratio.

### `train_model.py`

Runs 10-fold cross-validation training on the training dataset specified in
`training_config.yaml`. After training, the best-performing fold is copied into
the configured `best_model` directory.

### `predict_properties.py`

Loads a released or newly trained checkpoint and predicts a property value for
each molecule in an input CSV file.

### `evaluate_model_metrics.py`

Runs prediction on labeled datasets and computes:

- mean absolute error (`MAE`)
- root mean squared error (`RMSE`)
- coefficient of determination (`R2`)

It also exports detailed prediction tables and a summary CSV.

### `training_config.yaml`

Default training configuration file. It defines:

- dataset paths
- target column
- model hyperparameters
- training hyperparameters
- checkpoint output directory

### `data_core/data_utils.py`

Provides the data pipeline used by both training and inference:

- reads CSV files
- extracts SMILES and targets
- generates RDKit descriptor features
- creates K-fold indices
- splits datasets by index

### `model_core/model_wrapper.py`

Defines the local `DMPNNPredictor` wrapper around the Chemprop model.

### `training_core/engine.py`

Contains the core training utilities:

- one-epoch training
- validation/inference loops
- optimizer construction
- learning-rate scheduling
- metric calculation

### `__init__.py` files

The `__init__.py` files mark `data_core`, `model_core`, and `training_core` as
Python packages so they can be imported by the main scripts.

## Recommended Usage Order

Two common usage scenarios are expected.

### Scenario A: Use the released models directly

1. Prepare an input CSV containing a `smiles` column.
2. Run `predict_properties.py` with the desired released checkpoint.
3. If a labeled test set is available, run `evaluate_model_metrics.py`.

### Scenario B: Retrain the models

1. Place the full dataset in `../DataSets/Property Dataset/`.
2. Create train/test splits using either:
   - `split_dataset_by_fps.py`
   - `split_dataset_randomly.py`
3. Edit `training_config.yaml`.
4. Run `train_model.py`.
5. Use `predict_properties.py` for inference.
6. Use `evaluate_model_metrics.py` for metric reporting.

## Example Commands

Run all commands from this folder.

### 1. Build an FPS split

```bash
python split_dataset_by_fps.py
```

### 2. Build a random split

```bash
python split_dataset_randomly.py
```

### 3. Train a model

```bash
python train_model.py --config training_config.yaml
```

### 4. Predict with the released `D` model

```bash
python predict_properties.py --input input.csv --checkpoint_dir Checkpoints/DetonationVelocity/best_model --output predictions_d.csv
```

### 5. Predict with the released `Td` model

```bash
python predict_properties.py --input input.csv --checkpoint_dir Checkpoints/ThermalDecomposition/best_model --output predictions_td.csv
```

### 6. Evaluate a labeled dataset

```bash
python evaluate_model_metrics.py
```

## Requirements

Install the dependencies with:

```bash
pip install -r requirements.txt
```

The required packages include:

- `chemprop==1.6.1`
- `torch`
- `rdkit`
- `pandas`
- `numpy`
- `scikit-learn`
- `pyyaml`
- `tqdm`

## Notes

- `training_config.yaml` is provided as an example configuration and defaults to
  the `Td` task.
- To train the `D` model instead, update the dataset paths, target column, and
  save directory in `training_config.yaml`.
- The released checkpoint folders contain their own `config.yaml` files, which
  are used automatically by `predict_properties.py` during inference.
