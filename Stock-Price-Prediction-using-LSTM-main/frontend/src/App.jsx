import { useEffect, useMemo, useRef, useState } from "react";
import Plotly from "plotly.js-dist-min";

const metrics = [
  { label: "Signal Strength", value: "Adaptive" },
  { label: "Model Core", value: "LSTM + Web Scraping" },
  { label: "Update Mode", value: "Realtime Fetch" },
];

const advantages = [
  "Transparent pipeline from data to forecast",
  "Customizable model and indicators",
  "Runs locally without subscriptions",
  "News context alongside predictions",
  "Fast iteration for experiments",
];

const gaps = [
  "No broker integrations or live trading",
  "Scraped data can be rate-limited",
  "Not optimized for thousands of tickers",
  "No third-party audited metrics",
];

const sources = [
  { name: "TradingView", url: "https://www.tradingview.com/" },
  { name: "TrendSpider", url: "https://trendspider.com/" },
  { name: "Trade Ideas", url: "https://www.trade-ideas.com/" },
  { name: "Tickeron", url: "https://tickeron.com/" },
  { name: "QuantConnect", url: "https://www.quantconnect.com/" },
  { name: "Alpha Vantage", url: "https://www.alphavantage.co/" },
];

const featureLabels = {
  prediction: "Prediction",
  charting: "Charting",
  news: "News",
};

const coreFeatures = ["prediction", "charting", "news"];

const quickNews = [
  "Macro volatility remains elevated",
  "AI sector appetite holds steady",
  "Rates outlook stabilizing",
];

function formatMoney(value) {
  if (value === null || value === undefined) {
    return "--";
  }
  return `$${Number(value).toFixed(2)}`;
}

export default function App() {
  const chartRef = useRef(null);
  const [ticker, setTicker] = useState("AAPL");
  const [days, setDays] = useState(7);
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState("idle");
  const [error, setError] = useState("");
  const [metricsReport, setMetricsReport] = useState(null);
  const [metricsStatus, setMetricsStatus] = useState("idle");

  const comparisonApps = [
    {
      name: "Your App",
      url: "#",
      features: {
        prediction: true,
        charting: true,
        news: true,
      },
      accuracy: metricsReport
        ? `Directional Accuracy ${metricsReport.aggregate.directional_accuracy.toFixed(2)}% | RMSE ${metricsReport.aggregate.rmse.toFixed(2)} | MAPE ${metricsReport.aggregate.mape.toFixed(2)}%`
        : metricsStatus === "loading"
        ? "Computing accuracy..."
        : "Accuracy pending",
    },
    {
      name: "TrendSpider",
      url: "https://trendspider.com/",
      features: {
        prediction: true,
        charting: true,
        news: false,
      },
      accuracy: "Accuracy not disclosed",
    },
    {
      name: "Trade Ideas",
      url: "https://www.trade-ideas.com/",
      features: {
        prediction: true,
        charting: true,
        news: false,
      },
      accuracy: "Accuracy not disclosed",
    },
    {
      name: "Tickeron",
      url: "https://tickeron.com/",
      features: {
        prediction: true,
        charting: false,
        news: false,
      },
      accuracy: "Accuracy not disclosed",
    },
    {
      name: "TradingView",
      url: "https://www.tradingview.com/",
      features: {
        prediction: false,
        charting: true,
        news: true,
      },
      accuracy: "Not a forecasting engine",
    },
  ];

  const latestPrice = useMemo(() => {
    if (!result?.history?.length) {
      return null;
    }
    return result.history[result.history.length - 1]?.close;
  }, [result]);

  useEffect(() => {
    if (!result || !chartRef.current) {
      return;
    }

    const history = result.history ?? [];
    const preds = result.predictions ?? [];
    const gap = 6;

    const historyX = history.map((_, idx) => idx);
    const forecastX = preds.map((_, idx) => history.length + gap + idx);

    const historyHover = history.map(
      (item, idx) => `${item.date}<br>Close: $${Number(item.close).toFixed(2)}`
    );
    const forecastHover = preds.map(
      (item, idx) => `${item.date}<br>Forecast: $${Number(item.price).toFixed(2)}`
    );

    const tickEvery = Math.max(1, Math.floor(history.length / 6));
    const historyTicks = history
      .map((item, idx) => (idx % tickEvery === 0 ? { x: idx, label: item.date } : null))
      .filter(Boolean);
    const forecastTicks = preds
      .map((item, idx) =>
        idx === 0 || idx === preds.length - 1
          ? { x: history.length + gap + idx, label: item.date }
          : null
      )
      .filter(Boolean);
    const ticks = [...historyTicks, ...forecastTicks];

    const historyTrace = {
      x: historyX,
      y: history.map((d) => d.close),
      type: "scatter",
      mode: "lines",
      name: "Historical",
      line: { color: "#384959", width: 3, shape: "spline", smoothing: 0.9 },
      hoverinfo: "text",
      hovertext: historyHover,
    };

    const predictionTrace = {
      x: forecastX,
      y: preds.map((d) => d.price),
      type: "scatter",
      mode: "lines+markers",
      name: "Forecast",
      line: { color: "#88bdf2", width: 3, dash: "dot", shape: "spline", smoothing: 0.9 },
      marker: { size: 6 },
      hoverinfo: "text",
      hovertext: forecastHover,
    };

    Plotly.react(
      chartRef.current,
      [historyTrace, predictionTrace],
      {
        margin: { l: 56, r: 24, t: 24, b: 48 },
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(0,0,0,0)",
        font: { family: "Space Grotesk, sans-serif", color: "#0f172a" },
        xaxis: {
          showgrid: false,
          zeroline: false,
          tickfont: { size: 11, color: "#596173" },
          tickmode: "array",
          tickvals: ticks.map((item) => item.x),
          ticktext: ticks.map((item) => item.label),
          tickangle: -25,
        },
        yaxis: {
          gridcolor: "rgba(15,23,42,0.08)",
          zeroline: false,
          tickfont: { size: 11, color: "#596173" },
        },
        legend: {
          orientation: "h",
          y: 1.12,
          x: 0,
          font: { size: 12 },
        },
      },
      { displayModeBar: false, responsive: true }
    );
  }, [result]);


  async function handleMetrics() {
    if (!result?.ticker) {
      return;
    }
    setMetricsStatus("loading");
    try {
      const response = await fetch("/api/metrics", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tickers: [result.ticker] }),
      });

      if (!response.ok) {
        throw new Error("Metrics unavailable");
      }

      const payload = await response.json();
      setMetricsReport(payload);
      setMetricsStatus("success");
    } catch (err) {
      setMetricsStatus("error");
    }
  }

  async function handleSubmit(event) {
    event.preventDefault();
    setStatus("loading");
    setError("");

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ticker,
          days: Number(days),
          epochs: 20,
          batch_size: 16,
        }),
      });

      if (!response.ok) {
        const payload = await response.json();
        throw new Error(payload?.detail || "Prediction failed");
      }

      const payload = await response.json();
      setResult(payload);
      setStatus("success");
    } catch (err) {
      setStatus("error");
      setError(err.message || "Something went wrong");
    }
  }


  return (
    <div className="page ellipsis-all">
      <div className="backdrop">
        <div className="glow one" />
        <div className="glow two" />
        <div className="grain" />
      </div>

      <header className="hero">
        <div className="hero-text reveal" style={{ "--delay": "0ms" }}>
          <span className="eyebrow">Stock Pulse</span>
          <h1>
            Forecasts with
            <span className="accent"> signal depth</span>
            and calmer noise.
          </h1>
          <p>
            Blend multi-source market data with LSTM learning. Train a forecast,
            watch the trajectory settle, and read the latest headlines in one
            flow.
          </p>
          <div className="hero-actions" />
        </div>

        <div className="hero-card reveal" style={{ "--delay": "120ms" }}>
          <div className="hero-card__top">
            <div>
              <span className="label">Latest Close</span>
              <h2>{formatMoney(latestPrice)}</h2>
            </div>
            <div className="chip">LSTM ACTIVE</div>
          </div>
          <div className="hero-card__stats">
            {metrics.map((metric) => (
              <div key={metric.label}>
                <span>{metric.label}</span>
                <strong>{metric.value}</strong>
              </div>
            ))}
          </div>
        </div>
      </header>

      <main className="grid">
        <section className="panel run reveal" style={{ "--delay": "180ms" }}>
          <div className="panel-header">
            <div>
              <h3>Run Prediction</h3>
              <p>Choose a ticker and predict the next window.</p>
            </div>
            <div className="pulse" />
          </div>
          <form className="form" onSubmit={handleSubmit}>
            <label>
              Ticker
              <input
                value={ticker}
                onChange={(event) => setTicker(event.target.value.toUpperCase())}
                placeholder="AAPL"
                maxLength={6}
              />
            </label>
            <label>
              Days Ahead
              <input
                type="number"
                min={1}
                max={30}
                value={days}
                onChange={(event) => setDays(event.target.value)}
              />
            </label>
            <button className="solid" type="submit" disabled={status === "loading"}>
              {status === "loading" ? "Training..." : "Run Forecast"}
            </button>
          </form>
          {status === "error" && <p className="error">{error}</p>}
          {result && (
            <div className="result">
              <div>
                <span className="label">Signal</span>
                <strong>{result.recommendation}</strong>
              </div>
              <div>
                <span className="label">Expected Move</span>
                <strong>{result.pct_change.toFixed(2)}%</strong>
              </div>
              <div>
                <span className="label">Last Close</span>
                <strong>{formatMoney(result.last_close)}</strong>
              </div>
            </div>
          )}
        </section>

        <section className="panel chart reveal" style={{ "--delay": "240ms" }}>
          <div className="panel-header">
            <div>
              <h3>Price Trajectory</h3>
              <p>Historical window plus forecasted drift.</p>
            </div>
          </div>
          <div className="chart-area" ref={chartRef}>
            {!result && (
              <div className="chart-empty">
                <p>Run a forecast to render the chart.</p>
                <div className="dots">
                  <span />
                  <span />
                  <span />
                </div>
              </div>
            )}
          </div>
        </section>

        <section className="panel market reveal" style={{ "--delay": "255ms" }}>
          <div className="panel-header">
            <div>
              <h3>Market Pulse</h3>
              <p>Recent signals and curated headlines.</p>
            </div>
          </div>
          <div className="news">
            {(result?.news ?? []).slice(0, 10).map((item) => (
              <a key={item.link} href={item.link} target="_blank" rel="noreferrer">
                <span>{item.source}</span>
                <strong className="ellipsis-2">{item.headline}</strong>
                <em>{item.time_ago}</em>
              </a>
            ))}
            {!result && (
              <div className="news-placeholder">
                {quickNews.map((line) => (
                  <p key={line}>{line}</p>
                ))}
              </div>
            )}
          </div>
        </section>


        <section className="panel compare-matrix reveal" style={{ "--delay": "285ms" }}>
          <div className="panel-header">
            <div>
              <h3>Prediction App Comparison</h3>
              <p>Feature coverage and accuracy disclosure status.</p>
            </div>
            <button
              className="ghost"
              type="button"
              onClick={handleMetrics}
              disabled={!result || metricsStatus === "loading"}
            >
              {metricsStatus === "loading" ? "Computing..." : "Compute Accuracy"}
            </button>
          </div>
          <div className="matrix">
            {comparisonApps.map((app) => {
              const score = coreFeatures.filter((feature) => app.features[feature]).length;
              const scoreMax = coreFeatures.length;
              return (
                <div className="matrix-row" key={app.name}>
                  <div className="matrix-title">
                    {app.url === "#" ? (
                      <span>{app.name}</span>
                    ) : (
                      <a href={app.url} target="_blank" rel="noreferrer">
                        {app.name}
                      </a>
                    )}
                    <span className="matrix-accuracy">{app.accuracy}</span>
                  </div>
                  <div className="matrix-bar">
                    <div
                      className="matrix-bar__fill"
                      style={{ width: `${(score / scoreMax) * 100}%` }}
                    />
                  </div>
                  <div className="matrix-features">
                    {Object.entries(app.features).map(([key, value]) => (
                      <span key={key} className={value ? "on" : "off"}>
                        {featureLabels[key]}
                      </span>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
          <p className="compare-note">
            Accuracy numbers come from the latest available data. External apps
            are listed only with what they publish.
          </p>
          {!result && (
            <p className="muted">Run a forecast first to compute accuracy.</p>
          )}
        </section>

      </main>
    </div>
  );
}
