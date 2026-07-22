# Curve Fitting Workflow

## Overview

This folder contains the code used to construct cumulative molecule-count
curves, evaluate multiple fitting formulas, select the final formula, and export
the final Weibull fitting results.

The workflow uses two cumulative series:

- `VNU` (Valid, Novel, and Unique molecules)
- `D_Td_Selected` (heat-resistant energetic molecules filtered by `D >= 6000`
  and `Td >= 300`)

All input CSV files are expected under the local `CSV/` folder, and all script
outputs are written to the local `Results/` folder.

## Folder Structure

- `build_dtd_cumulative_data.py`
  - Rebuilds the `D_Td_Selected` cumulative count data from the filtered
    molecular property table.
- `formula_models.py`
  - Core library of fitting formulas, prediction functions, ranking logic, and
    plotting utilities.
- `run_formula_selection.py`
  - Runs multi-formula fitting and produces model ranking and summary tables.
- `export_weibull_results.py`
  - Uses the selected Weibull formula to export the final fitting results and
    plotting CSV files.

## Input Files

The scripts use the following CSV inputs from the `CSV/` folder:

- `Filtered Molecules (Valid, Novel & Unique).csv`
  - Molecular property table used to rebuild the filtered `D_Td` cumulative
    series.
- `Cumulative Data (Valid, Novel & Unique).csv`
  - Cumulative count data for the `VNU` series.
- `Cumulative Data (D6000,Td300).csv`
  - Cumulative count data for the `D_Td_Selected` series.

## Execution Order

Run the scripts in the following order:

1. `build_dtd_cumulative_data.py`
2. `run_formula_selection.py`
3. `export_weibull_results.py`

## Script Roles

### `build_dtd_cumulative_data.py`

This script:

- reads `Filtered Molecules (Valid, Novel & Unique).csv`
- applies the `D >= 6000` and `Td >= 300` filter
- rebuilds cumulative counts using `source_row_index`
- writes:
  - filtered energetic molecules table
  - bucket-level count table
  - full cumulative table
  - simplified cumulative table for downstream fitting

### `formula_models.py`

This is the core fitting module. It provides:

- definitions of all candidate fitting formulas
- model prediction functions
- plateau estimation
- validation and ranking rules
- fitting-data export helpers

It is imported by both:

- `run_formula_selection.py`
- `export_weibull_results.py`

### `run_formula_selection.py`

This script performs formula comparison on both cumulative series. It:

- loads `formula_models.py`
- runs a broad model pool and a paper-oriented model pool
- computes validation and full-range fitting errors
- ranks candidate formulas
- writes ranking tables, top-3 summaries, best-model summaries, and fitted CSVs

### `export_weibull_results.py`

This script exports the final Weibull results after model selection. It:

- reads the `VNU` and `D_Td_Selected` cumulative series
- fits the Weibull model to both series
- extrapolates the curves to `400,000,000`
- writes:
  - single-series Weibull fitting CSVs
  - combined partitioned CSV for plotting
  - local comparison CSV for the first `15,000,000` generated molecules

## Output Files

The scripts write their outputs to the `Results/` folder. Main outputs include:

- formula ranking tables
- top-3 and best-model summaries
- full fitted curve CSVs
- final Weibull export CSVs

## Usage

Run the scripts from this folder:

```bash
python build_dtd_cumulative_data.py
python run_formula_selection.py
python export_weibull_results.py
```

## Requirements

The code expects a Python environment with at least the following packages:

- `numpy`
- `pandas`
- `scipy`
- `matplotlib`
