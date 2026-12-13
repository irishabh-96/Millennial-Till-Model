[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25158955.svg)](https://doi.org/10.5281/zenodo.25158955)

# Millennial-Till Model

## Model Overview

Millennial-Till is an extension of the Millennial soil organic carbon (SOC) modeling framework that explicitly represents the effects of conventional tillage (CT) and no-tillage (NT) on SOC dynamics. The framework incorporates two key tillage-related mechanisms:

- Aggregate breakdown under conventional tillage, which exposes occluded organic carbon to decomposition.
- Differences in crop residue incorporation under conventional tillage and no-tillage.

The model couples soil carbon cycling with soil water balance processes to investigate contrasting SOC responses to NT across climatic, crop productivity, and soil texture gradients.

This repository contains the model implementations, calibration frameworks, site-specific inputs, dynamic simulations, sensitivity analyses, uncertainty propagation frameworks, carbon tracking experiments, and visualization notebooks associated with the study.

## Repository Structure

### 1. Millennial-Till Calibration

Contains the framework for calibrating Millennial-Till using observed SOC stocks under NT conditions across eight median sites: POI, ZAN, PGL, BC, DOU, JIN, LOU, and AF.

The calibration framework uses analytical steady-state solutions and literature-based constraints on MAOC turnover time and mineral saturation. The maximum aggregate carbon capacity is calibrated against observed NT SOC stocks.

- `millennial_steady_state.py` — Analytical NT steady-state model and parameter calibration.
- `millennial_nt.py` — Hourly Millennial-Till implementation under NT.
- `millennial_ct.py` — Millennial-Till implementation incorporating conventional tillage processes.
- `Execute_All_Sites.ipynb` — Parameter calibration, hourly steady-state verification, and dynamic CT–NT simulations.
- `settings-checking.json` — Model parameters, site-specific inputs, and calibration settings.
- `settings-calibrated.json` — Calibrated model parameters and site-specific inputs.

### 2. Millennial-Till execution

Contains the framework for dynamic simulations and uncertainty propagation using the calibrated Millennial-Till model.

- `millennial_ct.py`, `millennial_nt.py`, and `millennial_steady_state.py` — Model implementations and analytical solutions.
- `Execution File.ipynb` — Executes dynamic CT–NT simulations across the eight median sites.
- `Uncertainty_Propagation.ipynb` — Evaluates uncertainty in simulated SOC changes arising from uncertainty in calibrated model parameters.
- `settings-calibrated.json` — Calibrated parameters and simulation inputs.
- `settings-checking.json` — Model configuration and site-specific inputs.

Dynamic simulations consist of a 3000-year CT spin-up followed by 30 years of NT. The mean SOC stock over the final 100 years of CT is used as the baseline. Simulated SOC changes are evaluated at the respective durations of NT adoption reported for each site.

### 3. CENTURY Calibration

Contains the calibration framework for the CENTURY model used for comparison with Millennial-Till.

The decomposition rates of ACTIVE, SLOW, and PASSIVE SOC pools are calibrated against observed NT SOC stocks while accounting for literature-based constraints on pool contributions and turnover times.

- `century_nt.py` — CENTURY model implementation under NT conditions.
- `calibrate_century.py` — Supporting functions for parameter calibration.
- `CENTURY Calibration.ipynb` — Constrained numerical calibration and equilibrium evaluation.
- `settings.json` — Model parameters, calibration settings, and site-specific inputs.

### 4. Century_Master_File

Contains the calibrated CENTURY model implementation for dynamic CT–NT simulations and uncertainty propagation.

- `century_ct_nt.py` — CENTURY model implementation under CT and NT.
- `Execution File CENTURY.ipynb` — Executes dynamic CENTURY simulations.
- `Uncertainty Propagation CENTURY.ipynb` — Propagates uncertainty in calibrated decomposition rates through dynamic simulations.
- `settings-constrained.json` — Calibrated CENTURY parameters and site-specific inputs.
- `forcing.npz` — Archived forcing arrays generated during calibration.

### 5. Sensitivity Analysis

Contains the Millennial-Till sensitivity analysis framework used to investigate the effects of variations in crop productivity, dryness-index-dependent tillage intensity, and soil hydraulic properties on simulated SOC changes following NT adoption.

- `millennial_ct.py` and `millennial_nt.py` — Model implementations used in the sensitivity experiments.
- `Sensitivity_Analysis.ipynb` — Defines and executes the sensitivity scenarios and visualizes the results.
- `settings-calibrated.json` — Baseline calibrated parameters and site-specific inputs.

### 6. Carbon tracking

Contains the framework for tracking the fate of newly introduced carbon under CT and NT conditions.

- `Model.py` — Model implementation supporting carbon tracking simulations.
- `Source_Tracer.py` — Tracks the redistribution of newly introduced carbon across SOC pools and its losses through respiration and leaching.
- `Execution File.ipynb` — Executes model spin-up and carbon tracking simulations.
- `Carbon tracking.ipynb` — Analyzes carbon retention, redistribution, and losses.
- `settings-calibrated.json` — Calibrated model parameters and site-specific inputs.
- `Results_SourceFlux/` — Carbon tracking simulation outputs.

### 7. Analysis and Visualization

The following notebooks are provided in the root directory for analyzing and visualizing model outputs:

- `Carbon Pools and fluxes PDF.ipynb` — Sample simulation analyzing SOC pools and carbon fluxes under CT and NT.
- `Observed vs Simulated change in SOC (Millennial-Till).ipynb` — Compares observed and simulated SOC responses to NT adoption across the eight median sites.
- `Porosity, Saturated Hydraulic Conductivity - Millennial Till.ipynb` — Analyzes soil porosity and saturated hydraulic conductivity within the Millennial-Till framework.
- `SiteInformationTable.xlsx` — Site information and associated data.

## Parameter Uncertainty Propagation

Parameter uncertainty is propagated through both Millennial-Till and CENTURY using Latin hypercube sampling (LHS).

For each model, 1000 parameter combinations are generated from independent uniform distributions within ±20% of the respective calibrated parameter values. The same parameter combinations are applied across all eight median sites.

The 2.5th and 97.5th percentiles of simulated SOC changes define the central 95% parameter-induced uncertainty intervals.

## Model Execution

The models are implemented in Python and executed using Jupyter notebooks.

The principal Python dependencies include:

- NumPy
- Pandas
- SciPy
- Matplotlib
- Numba
- Joblib
- tqdm
- openpyxl
- Jupyter

Run the notebooks from their respective directories, alongside the corresponding Python modules and configuration files.

The recommended execution sequence is:

1. Calibrate Millennial-Till and CENTURY using their respective calibration notebooks.
2. Perform dynamic simulations using the calibrated parameter settings.
3. Execute sensitivity analysis, uncertainty propagation, and carbon tracking experiments.
4. Analyze and visualize the generated simulation outputs.

The supplied calibrated configuration files may be used without repeating parameter calibration.

## Citation

An archived version of this repository is available through Zenodo using the DOI provided at the top of this document.

Please cite the associated manuscript and archived model version when using this framework.

## License

See the `License` file for information regarding the use and distribution of the model source code.

## Contact

For questions related to model development, implementation, or simulations, please contact:

**Rishabh Singh**  

6. Contact

For questions related to model development, implementation, or simulations, contact:

Rishabh Singh
irishabh1996@tamu.edu
