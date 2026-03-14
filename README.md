# GBPUSD Directional Prediction Pipeline

XGBoost → CatBoost migration project for predicting 4H GBPUSD candle direction.

## Structure

```
New-Start/
├── data/
│   ├── raw/          # Original MT5 OHLCV exports
│   └── processed/    # Built training & OOS datasets
├── pipeline/         # Shared feature engineering
│   ├── prepare_dataset.py
│   ├── settings.py
│   └── dataset_analyzer.py
├── models/
│   ├── xgboost/      # Reference XGBoost implementation
│   └── catboost/     # Active CatBoost implementation (WIP)
├── evaluation/
│   ├── model_analyzer/  # Flask dashboard
│   └── tools/           # Optuna utilities
├── deployment/
│   ├── mql_connector/   # MT5 data bridge
│   └── mt5_api/         # Live trading loop
├── fundamental_tools/   # Economic data loaders (SQLite)
└── research/            # Parked experiments (Transformer, etc.)
```

## Quick Start

```bash
pip install -r requirements.txt
cd pipeline
python prepare_dataset.py     # Build datasets from raw CSV
python dataset_analyzer.py    # EDA and correlation plots
cd ../models/catboost
python train.py               # Train CatBoost baseline
```

## Pipeline Status
- [x] Phase 1 — Project unified into single repo
- [ ] Phase 2 — Fix data pipeline + XGBoost baseline
- [ ] Phase 3 — CatBoost implementation
