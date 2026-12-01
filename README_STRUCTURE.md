# Polymarket Insider Detection - Repository Structure

## Overview
This repository contains code and data for detecting insider trading on Polymarket prediction markets using machine learning.

## Folder Organization

### `/models`
Training scripts for different machine learning models:
- **RandomForest**: `randomforest*.py`, `0ir_randomforest.py`, `25ir_randomforest.py`
- **XGBoost**: `xgboost*.py`, `0ir_xgboost.py`, `25ir_xgboost.py`
- **CatBoost**: `catboost*.py`

### `/notebooks`
Jupyter notebooks for exploratory analysis and model evaluation:
- `insiders.ipynb` - Main insider analysis notebook
- `catboost.ipynb`, `randomforest.ipynb`, `xgboost.ipynb` - Model-specific analyses
- `isoforest.ipynb`, `lightgbm.ipynb`, `stacking.ipynb` - Other model experiments
- `test.ipynb`, `tryboost.ipynb` - Testing and experimentation

### `/scripts`
Utility scripts for data processing and analysis:
- `metadata_layer.py` - Metadata feature engineering
- `build_dataset_with_metadata.py` - Dataset construction
- `supercompute.py` - Large-scale computation and scanning
- `scan_markets.py` - Market data collection
- Data processing and utility scripts

### `/analysis`
Analysis and visualization scripts:
- `plot_*.py` - Visualization scripts for results
- `audit_pair*.py` - Pairwise audit analysis
- `cluster_*.py` - Clustering analysis
- `compare_*.py` - Model/parameter comparison scripts
- `lr_*.py` - Logistic regression analysis

### `/outputs`
Generated results and artifacts (organized by type):
- `/results` - CSV files with model predictions and metrics
- `/logs` - Training and execution logs
- `/plots` - Generated PNG plots, curves, and visualizations
- `/audit` - Audit output and analysis results

### `/docs`
Documentation:
- `Polymarket_insider_prediction.pdf` - Research paper
- `feature_reference.md` - Feature definitions and references
- `xgboost_comparison.md` - Model comparison notes

### `/utils`
Utility files:
- `requirements.txt` - Python dependencies
- `metadata_features.txt` - Feature list and descriptions

### Other Folders
- `/cache` - Cached data and model artifacts
- `/polycluster` - Clustering library/module
- `/.log_backup` - Backup of old logs

## Quick Navigation

**To run models**: See `/models` folder
**To explore data**: See `/notebooks` folder  
**To analyze results**: See `/analysis` folder
**To see outputs**: Check `/outputs` folder
