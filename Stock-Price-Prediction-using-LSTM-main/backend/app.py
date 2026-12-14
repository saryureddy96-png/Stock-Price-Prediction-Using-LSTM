import logging
import os
import time
from datetime import timedelta
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

logging.getLogger("tensorflow").setLevel(logging.ERROR)

from backend.stock_predictor import StockPredictor

app = FastAPI(title="Stock Prediction API", version="1.0.0")

_metrics_cache = {}
_cache_ttl_sec = 60 * 60

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"] ,
)


class PredictRequest(BaseModel):
    ticker: str = Field(..., min_length=1)
    days: int = Field(7, ge=1, le=30)
    start_date: str = "2023-01-01"
    end_date: Optional[str] = None
    epochs: int = Field(20, ge=1, le=100)
    batch_size: int = Field(16, ge=4, le=128)


class MetricsRequest(BaseModel):
    tickers: List[str] = Field(default_factory=lambda: ["AAPL", "MSFT", "NVDA", "AMZN", "TSLA"])
    start_date: str = "2025-04-16"
    end_date: Optional[str] = None
    epochs: int = Field(15, ge=1, le=60)
    batch_size: int = Field(16, ge=4, le=128)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictRequest):
    ticker = request.ticker.strip().upper()
    if not ticker:
        raise HTTPException(status_code=400, detail="Ticker is required")

    predictor = StockPredictor(ticker, start_date=request.start_date, end_date=request.end_date)

    if not predictor.get_stock_data():
        raise HTTPException(status_code=400, detail="Failed to fetch stock data")

    predictor.get_stock_news_fixed(max_articles=10)
    predictor.prepare_data()
    predictor.build_model()
    predictor.train_model(epochs=request.epochs, batch_size=request.batch_size)

    predictions = predictor.predict_future(days=request.days)
    recommendation, pct_change = predictor.get_recommendation(predictions)

    history = predictor.data.tail(120)
    history_data = [
        {"date": idx.strftime("%Y-%m-%d"), "close": float(row["Close"])}
        for idx, row in history.iterrows()
    ]

    future_dates = pd.date_range(
        start=predictor.data.index[-1] + timedelta(days=1),
        periods=request.days,
    )
    prediction_data = [
        {"date": date.strftime("%Y-%m-%d"), "price": float(price)}
        for date, price in zip(future_dates, predictions)
    ]

    return {
        "ticker": ticker,
        "history": history_data,
        "predictions": prediction_data,
        "recommendation": recommendation,
        "pct_change": float(pct_change),
        "news": predictor.news_data,
        "last_close": float(predictor.data["Close"].iloc[-1]),
    }


@app.post("/metrics")
def metrics(request: MetricsRequest):
    cache_key = (
        tuple([t.upper() for t in request.tickers]),
        request.start_date,
        request.end_date,
        request.epochs,
        request.batch_size,
    )
    cached = _metrics_cache.get(cache_key)
    if cached and (time.time() - cached["ts"]) < _cache_ttl_sec:
        return cached["payload"]

    results = []
    for raw_ticker in request.tickers:
        ticker = raw_ticker.strip().upper()
        if not ticker:
            continue

        predictor = StockPredictor(ticker, start_date=request.start_date, end_date=request.end_date)
        if not predictor.get_stock_data():
            continue

        try:
            metrics_data = predictor.evaluate_metrics(
                epochs=request.epochs,
                batch_size=request.batch_size,
            )
            results.append({"ticker": ticker, **metrics_data})
        except Exception:
            continue

    if not results:
        raise HTTPException(status_code=400, detail="No metrics could be computed")

    aggregate = {
        "rmse": float(sum(r["rmse"] for r in results) / len(results)),
        "mae": float(sum(r["mae"] for r in results) / len(results)),
        "mape": float(sum(r["mape"] for r in results) / len(results)),
        "directional_accuracy": float(
            sum(r["directional_accuracy"] for r in results) / len(results)
        ),
        "samples": int(sum(r["samples"] for r in results)),
    }

    payload = {
        "tickers": request.tickers,
        "start_date": request.start_date,
        "end_date": request.end_date,
        "aggregate": aggregate,
        "per_ticker": results,
    }

    _metrics_cache[cache_key] = {"ts": time.time(), "payload": payload}
    return payload


