# 📈 Algorithmic Trading Pipeline: Price Direction Predictor

![Python](https://img.shields.io/badge/Python-3.12-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-Enabled-orange)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-yellowgreen)
![Status](https://img.shields.io/badge/Status-V1.0_Baseline-success)

## 🎯 Project Overview

This repository contains an end-to-end Machine Learning pipeline designed to predict the next-day price direction (Up/Down) of financial assets (currently tailored for Apple Inc. - `AAPL`). 

Rather than relying on raw prices and random splits, this project emphasizes strict quantitative finance principles: robust feature engineering, avoidance of data leakage, and probability threshold tuning to evaluate realistic market signals.

## 🏗️ Repository Structure

The project follows a standard Data Science directory layout:

```text
algo-trading/
├── data/
│   ├── processed/          # Engineered datasets with targets (ignored in git)
│   └── raw/                # Raw OHLCV data from yfinance (ignored in git)
├── notebooks/
│   └── yfinance_aapl.ipynb # Interactive EDA, feature testing, and model prototyping
├── src/
│   ├── data_loader.py      # yfinance API ingestion and caching logic
│   ├── features.py         # Technical indicators (SMA, Volatility, Lagged Returns)
│   └── model.py            # XGBoost training, evaluation, and threshold logic
├── .gitignore              # Hides virtual environments and local data
├── requirements.txt        # Project dependencies
└── README.md               # This file
```

## 🧠 Core Engineering Principles Applied

### 1. Zero Data Leakage
Target variables are strictly shifted (`shift(-1)`) to ensure the model only predicts tomorrow's movement based on today's closing data. Raw non-stationary prices (`Close`) are dropped from the feature set.

### 2. Orthogonal Feature Engineering
The model trains on dynamically calculated features including:
- Daily Returns
- Rolling Volatility
- Simple Moving Averages (SMA_10, SMA_50)
- Historical Lag features

### 3. Conservative Decision Making
Standard `.predict()` uses a naive 0.5 threshold. This pipeline utilizes `.predict_proba()` to set custom confidence thresholds (e.g., `>= 0.65`), intentionally sacrificing Recall to improve Precision and avoid false market entries.

## 📊 V1.0 Baseline Results

The baseline XGBoost model trained strictly on OHLCV technical derivatives yields an accuracy of **~47-50%**.

**Note:** In algorithmic trading, achieving >55% accuracy on raw price-action alone often indicates overfitting or data leakage. This baseline represents a realistic, honest starting point (market noise) before the introduction of Alternative Data (Alt-Data).

## 🚀 Quick Start / Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/algo-trading.git
cd algo-trading
```

### 2. Activate your virtual environment (recommended)

```bash
python3 -m venv algo-trade
source algo-trade/bin/activate  # On Windows use: algo-trade\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the baseline model

```bash
python3 src/model.py
```

## 🛠️ Troubleshooting

### XGBoost Library Not Loaded (macOS)

If you are using a Mac (especially with Apple Silicon M-series chips) and encounter an `XGBoostError` regarding a missing `libomp.dylib` file, you need to install the OpenMP C++ runtime via Homebrew. Run this command in your terminal:

```bash
brew install libomp
```

## 🗺️ Roadmap (Next Steps)

To extract true market Alpha, the pipeline is transitioning from a purely technical model to a multimodal system.

- [x] **V1.0:** Technical Baseline (OHLCV, XGBoost, Feature Engineering)
- [ ] **V2.0 (In Progress):** Integration of Alternative Data. Building a microservice to fetch daily financial news headlines and applying NLP Sentiment Analysis (FinBERT) to generate a daily market sentiment score
- [ ] **V2.1:** Replacing static train/test splits with strict `TimeSeriesSplit` (Walk-Forward Validation) for production-grade backtesting

---

**Author:** Mukhamedali Daniyaruly | ML/NLP Engineer
