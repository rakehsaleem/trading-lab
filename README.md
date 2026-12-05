# Trading Lab

A modular stock forecasting research system using Python, yfinance, and machine learning.

## Project Structure

```
trading-lab/
├── data/               # Storage for raw and processed market data
│   ├── raw/            # Untouched CSVs or JSONs from MT5/APIs
│   └── processed/      # Cleaned data with features added
├── notebooks/          # Jupyter notebooks for EDA (Exploratory Data Analysis)
├── src/                # The core Python "engine"
│   ├── ingestion/      # Scripts to pull data from MT5 or yfinance
│   ├── features/       # Signal processing (calculating indicators, FFTs, etc.)
│   ├── models/         # AI model definitions (XGBoost, LSTMs, etc.)
│   └── backtest/       # The "Simulator" to check performance
├── models/             # Saved model files (.pkl, .h5) after training
├── config/             # YAML/JSON files for API keys and hyperparameters
└── requirements.txt    # Python dependencies
```

## Setup

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Configure your settings in `config/` directory (see `config.example.yaml` for template)

## Usage

### Workflow

1. **Data Ingestion**: Run `src/ingestion/mt5_fetch.ipynb` to fetch historical market data
2. **Feature Engineering**: Run `src/features/build_features.ipynb` to calculate technical indicators
3. **Model Training**: Run `src/models/train_xgboost.ipynb` to train the prediction model
4. **Backtesting**: Run `src/backtest/simple_backtest.ipynb` to evaluate strategy performance
5. **Inference**: Run `src/models/predict_tomorrow.ipynb` for the model's probability that SPY closes higher `horizon_days` trading days (default 5) after the latest completed bar

All parameters (symbol, horizon, train ratio, model and cost settings) come from
`config/config.yaml` if it exists, otherwise `config/config.example.yaml`.

### Correctness guarantees

- Features (`src/features/feature_engineering.py`) are causal and scale-free, and
  training and prediction share the same code.
- The target is NaN (and dropped) when its future close is unknown.
- Train and test are split chronologically with an embargo of `horizon_days` rows
  (`src/models/split.py`).
- The backtest trades on the **previous** bar's signal: `position_t = prediction_{t-1}`.

Run the checks with:

```bash
pytest -q tests
```

### Current results (honest baseline)

On the 2023-2026 out-of-sample period the model does **not** beat simple baselines:
accuracy is below "always predict up" and ROC AUC is about 0.52. Treat predictions as a
research output, not a trading signal.

## Coding Standards

- Type hinting for all Python functions
- Modular classes over long scripts
- Pandas DataFrames for all data handling
- Document mathematical logic of financial indicators
- Avoid look-ahead bias in backtesting

## Utilities

The project includes a shared utilities module (`src/utils/`) for common operations:

- **Path Resolution**: `get_project_root()`, `resolve_data_path()`, `resolve_model_path()`
- **Data Loading**: `load_raw_data()`, `load_processed_data()`
- **Model Loading**: `load_trained_model()` (auto-detects .pkl/.json)
- **Configuration**: `load_config()`, `get_config_value()`
