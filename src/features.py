import numpy as np
import pandas as pd
from data_loader import load_dataset

# NECESSARY CONFIGURATIONS FOR DATASET
TICKER_NAME = "AAPL"
START_DATE = "2000-01-01"
END_DATE = "2026-01-01"

# LOAD DATASET 
data = load_dataset(TICKER_NAME, START_DATE, END_DATE)

# REMOVE MULTIINDEX
if isinstance(data.columns, pd.MultiIndex):
	data.columns = data.columns.droplevel(1)

# FEATURE ENGINEERING
data["Returns"] = data["Close"].pct_change()

# SLIDING WINDOW
data["SMA_10"] = data["Close"].rolling(window=10).mean()
data["SMA_50"] = data["Close"].rolling(window=50).mean()

# VOLATILITY
data["Volatility"] = data["Returns"].rolling(window=10).std()

for i in range(1, 4):
	data[f"Lag_{i}"] = data["Returns"].shift(i)

# TARGET DATA
data["Target"] = np.where(data["Returns"].shift(-1) > 0, 1, 0)

# REMOVE nan Rows
data = data.dropna()

# FEATURES AND TARGET
features = ["Returns", "SMA_10", "SMA_50", "Close", "Lag_1", "Lag_2", "Lag_3"]
X = data[features]
y = data["Target"]

# SPLIT INDEX
split_index = int(0.8 * len(X))

# SPLIT INTO TRAIN AND TEST 
X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]
