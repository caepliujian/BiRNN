# Code Collection

## Overview

This folder contains the full code and data package used in this work. It is
organized into five subfolders covering the generated data, fitting workflow,
datasets, generator, and property prediction models.

## Folder Structure

### `CSV`

This folder contains the core CSV files used in the final analysis, including
the raw 10-million-molecule generation output, the filtered molecule tables,
and the cumulative data used for curve fitting.

### `Curve Fitting Code`

This folder contains the scripts used to rebuild cumulative count data, compare
multiple fitting formulas, select the final formula, and export the final
Weibull fitting results.

### `DataSets`

This folder contains the datasets used in this project, including the dataset
for the molecular generation model and the datasets for the detonation velocity
and thermal decomposition prediction models.

### `Generation Model`

This folder contains the final molecular generator checkpoint and the minimum
code required to reproduce the 10-million-molecule generation run.

### `Predictive Model`

This folder contains the code, trained checkpoints, and supporting modules used
for the detonation velocity and thermal decomposition temperature prediction
models.
