import yfinance as yf

def load_dataset(ticker_name: str = "AAPL", start_date: str = "2000-01-01", end_date: str = "2026-01-01"):
	dataset = yf.download(ticker_name, start=start_date, end=end_date)
	return dataset
	

