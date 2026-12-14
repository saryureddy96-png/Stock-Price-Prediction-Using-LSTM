# Stock-Price-Prediction-Using-LSTM


This project is a stock price prediction workflow built around an LSTM (Long Short-Term Memory) model. It fetches historical stock data, applies technical indicators, trains an LSTM model, predicts future prices, and visualizes actual vs predicted prices. It also fetches recent stock-related news headlines. A lightweight API and frontend are included for a local demo.

---

##  Features

-  **Stock price fetching** via web scraping, with Yahoo Finance historical data and current-price fallbacks from Google Finance, MarketWatch, or Investing.com.
-  **LSTM model** to predict multi-day stock prices (configurable window).
-  **Interactive visualizations** using Plotly (Matplotlib optional).
-  **Technical indicators** like RSI, MACD, Bollinger Bands, and moving averages.
-  **Market Pulse** headlines with deduped RSS + scraper fallbacks.
-  **Accuracy metrics** endpoint for RMSE/MAE/MAPE and directional accuracy.
-  **Comparison panel** showing feature coverage and your app’s accuracy summary.
-  **Fallback sample data generator** when only current price data is available.

---

##  Architecture

```mermaid
flowchart LR
	A[Data Sources<br/>Yahoo / Google / MarketWatch / Investing] --> B[Clean & Align<br/>missing-value handling]
	B --> C[Feature Engineering<br/>MA / RSI / MACD / Bollinger]
	C --> D[Scaling<br/>MinMax]
	D --> E[LSTM Model<br/>train / validate]
	E --> F[Predictions<br/>multi-day window]
	F --> G[Visualization<br/>Plotly (Matplotlib optional)]
	F --> H[News Fetch<br/>RSS + Finviz / MarketWatch / Google]
```

- **Ingestion**: Scrapes Yahoo Finance historical data when available; otherwise generates synthetic history from a scraped current price.
- **Indicators**: Computes MA/RSI/MACD/Bollinger for richer temporal features.
- **Model**: LSTM sequence model trained on scaled price windows; configured for multi-day forecasts.
- **Outputs**: Predicted prices, Plotly charts (Matplotlib optional), and latest related headlines.

---

##  Project Structure

```
Stock-Price-Prediction-Using-LSTM/
├── backend/
│   ├── app.py
│   ├── requirements.txt
│   └── stock_predictor.py
├── frontend/
│   ├── index.html
│   ├── package-lock.json
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx
│       ├── main.jsx
│       └── styles.css
├── package-lock.json
└── README.md
```

> If you're using Google Colab, upload your notebook and follow the cells in order.

---

##  How It Works

### 1. Fetch Stock Data
The script scrapes multiple sources. Yahoo Finance is used for historical data when available. If only a current price is found (Google Finance, MarketWatch, or Investing.com), it generates a synthetic historical series.

### 2. Feature Engineering
Calculates technical indicators:
- MA_10 / MA_50 (moving averages)
- RSI (Relative Strength Index)
- MACD (Moving Average Convergence Divergence)
- Bollinger Bands

### 3. Model Training
The LSTM model is trained on past stock prices (scaled with MinMaxScaler) to learn patterns and trends.

### 4. Prediction & Visualization
- Predicts the next N days of stock prices (configurable).
- Plots actual vs predicted prices using Plotly (Matplotlib optional).

### 5. News Fetching
Pulls RSS headlines for freshness, with scraper fallbacks (Finviz, MarketWatch, Google News).

### 6. Accuracy Metrics
Computes RMSE, MAE, MAPE, and directional accuracy on the test split via the API.

### 7. Comparison Panel
Shows feature coverage (Prediction, Charting, News) and your app’s accuracy summary.

How to read the accuracy numbers:
- **RMSE**: Root Mean Squared Error (lower is better).
- **MAE**: Mean Absolute Error (lower is better).
- **MAPE**: Mean Absolute Percentage Error (lower is better).
- **Directional Accuracy**: Percentage of times the model predicts the correct up/down move (e.g., 48.39%).

---

## Setup (Local)

### Prerequisites

- Python 3.9-3.12
- Node.js 18+

### 1) Create and activate a virtual environment (Windows PowerShell)

```bash
python -m venv .venv
. .venv/Scripts/Activate.ps1
```

### 2) Install backend dependencies

```bash
.venv/Scripts/python.exe -m pip install -r backend/requirements.txt
```

### 3) Install frontend dependencies

```bash
cd frontend
npm install
```

### 4) Run the backend (terminal 1)

```bash
cd ..
.venv/Scripts/python.exe -m uvicorn backend.app:app --reload
```

### 5) Run the frontend (terminal 2)

```bash
cd frontend
npm run dev
```

Open http://localhost:5173/ in your browser.

### Notebook

If you have a local notebook, run the cells sequentially in your environment.

---

##  Example Usage

```python
predictor = StockPredictor("AAPL")
predictor.get_stock_data()
predictor.get_stock_news_fixed()
predictor.prepare_data()
predictor.build_model()
predictor.train_model(epochs=20, batch_size=16)
predictions = predictor.predict_future(days=7)
predictor.plot_predictions(predictions, days=7)
predictor.display_news()
```

---

## Dependencies

- Backend Python deps: `backend/requirements.txt`
- Frontend deps: `frontend/package.json`

If you're using **Google Colab**, most libraries are pre-installed for the notebook.

## Troubleshooting

- **Uvicorn import error**: run from project root and use
	`.venv/Scripts/python.exe -m uvicorn backend.app:app --reload`.
- **npm can’t find package.json**: run `npm` commands inside `frontend/`.
- **pip ResolutionImpossible**: ensure you’re using the virtual env and reinstall with
	`.venv/Scripts/python.exe -m pip install -r backend/requirements.txt`.
- **Pylance missing imports**: ensure VS Code is using the workspace venv interpreter.

---

##  Notes

- Works best with stock symbols from **NASDAQ**, **NYSE**, etc.
- If a source provides only a current price (no history), synthetic historical data is generated for training.
- Modify sequence length, model structure, or add new indicators for improved accuracy.

---

## API Endpoints (Backend)

- `POST /predict` - Predict future prices and return history, forecast, recommendation, and news.
- `POST /metrics` - Compute accuracy metrics for one or more tickers.

---

##  Author

**Saryu A. Reddy**  
Hyderabad, India  
saryureddy96@gmail.com  
[GitHub](https://github.com/saryureddy96-png)
---

## License

This project is open-source and free to use under the [MIT License](https://opensource.org/licenses/MIT).
