# Molecule Generation

## Overview

This folder contains the generator checkpoint and the minimum code required to
reproduce the final large-scale molecule generation used in this project. The
current generation script is configured for:

- model type: `BiSyLSTM`
- fold: `1`
- epoch index: `9`
- temperature: `0.7`
- target count: `10,000,000`

The output file name is:

- `generated/molecules_fold_1_epochs_9_T_0.7_target_10000000.csv`

## Folder Structure

- `generate_10m_molecules.py`
  - Main entry script for molecule generation.
- `fb_rnn.py`
  - Generator wrapper class `BiSyLSTM`, including checkpoint loading and batch sampling.
- `two_out_lstm_v2.py`
  - Core PyTorch network definition used by `BiSyLSTM`.
- `one_hot_encoder.py`
  - Token encoder and decoder for SMILES strings.
- `helper.py`
  - Utility functions for SMILES cleanup and validation.
- `model_config.ini`
  - Configuration record for the final generator setting.
- `models/model_fold_1_epochs_9.dat`
  - Checkpoint file used by the generation script.

## Execution Flow

The generation workflow is:

1. Run `generate_10m_molecules.py`.
2. The script initializes `SMILESEncoder` from `one_hot_encoder.py`.
3. The script constructs `BiSyLSTM` from `fb_rnn.py`.
4. `BiSyLSTM` loads `models/model_fold_1_epochs_9.dat`.
5. `BiSyLSTM` calls the network defined in `two_out_lstm_v2.py` to sample molecules in batches.
6. The sampled one-hot outputs are decoded into SMILES strings.
7. Each SMILES string is cleaned with `clean_molecule()` from `helper.py`.
8. The final SMILES strings are written to the output CSV with generation time intervals.

## File Roles

### `generate_10m_molecules.py`

This is the only script that needs to be executed directly. It:

- sets generation parameters
- loads the checkpoint
- samples molecules in batches
- decodes and cleans the generated SMILES
- writes the final CSV output

### `fb_rnn.py`

This file defines the `BiSyLSTM` generator class. In the current workflow, it is
responsible for:

- building the generator object
- loading the `.dat` checkpoint
- generating one-hot encoded molecules by batch sampling

### `two_out_lstm_v2.py`

This file contains the low-level neural network structure used by `BiSyLSTM`.
It is not called directly by the user, but is imported and used inside
`fb_rnn.py`.

### `one_hot_encoder.py`

This file handles SMILES tokenization and conversion between:

- SMILES strings
- one-hot encoded tensor representations

In the current workflow, it is used at the beginning to encode the start token
and later to decode sampled tensors back into SMILES strings.

### `helper.py`

This file provides utility functions for SMILES processing. In the current
generation workflow, the main function used is:

- `clean_molecule()`

It removes generation padding and special tokens so that the saved output is the
cleaned SMILES string.

### `model_config.ini`

This file records the corresponding model settings, including:

- model type
- hidden units
- molecular size
- token encoding size
- training epochs
- batch size
- default sampling temperature

It serves as the configuration record for this generator package.

## Requirements

The code expects a Python environment with at least the following packages:

- `torch`
- `numpy`
- `tqdm`
- `pandas`
- `scikit-learn`
- `rdkit`

## Usage

Run the generation script from this folder:

```bash
python generate_10m_molecules.py
```

## Output

The generated CSV will be written to:

```text
generated/molecules_fold_1_epochs_9_T_0.7_target_10000000.csv
```

The output columns are:

- `SMILES`
- `Generation_Time_s`
