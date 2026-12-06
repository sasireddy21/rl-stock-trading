"""Data download and feature engineering.

Every feature on day t uses only prices and volume up to and including day t,
so the agent can never see the future. Market features are standardized with
the mean and standard deviation of the TRAINING period only.
"""
import os

import numpy as np
import pandas as pd

from .config import CFG

FEATURE_NAMES = (
    [f"ret_lag{i}" for i in range(20)]          # 20 most recent daily log returns
    + ["rsi14", "macd_hist", "price_vs_ma50", "vol20", "volume_z20"]
)                                               # + current position (added by the env) = 26


def download_prices(ticker, cache_dir=CFG.data_dir):
    """Download daily adjusted prices with yfinance and cache them as CSV."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{ticker}.csv")
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0, parse_dates=True)
    df = None
    try:                                           # 1st choice: Yahoo Finance (adjusted prices)
        import yfinance as yf
        try:                                       # generic "chrome" avoids curl_cffi version clashes
            from curl_cffi import requests as cr
            session = cr.Session(impersonate="chrome")
        except Exception:
            session = None
        df = yf.Ticker(ticker, session=session).history(start=CFG.data_start, end=CFG.data_end, auto_adjust=True)
        df.index = df.index.tz_localize(None)
        df = df[["Close", "Volume"]].dropna()
    except Exception as e:
        print(f"yfinance failed for {ticker} ({e}); trying Stooq instead")
    if df is None or len(df) == 0:                 # fallback: Stooq daily CSV
        url = f"https://stooq.com/q/d/l/?s={ticker.lower()}.us&i=d"
        df = pd.read_csv(url, index_col="Date", parse_dates=True)[["Close", "Volume"]]
        df = df.loc[CFG.data_start:CFG.data_end].dropna()
    if len(df) == 0:
        raise RuntimeError(f"No data downloaded for {ticker}. Check your internet connection.")
    df.to_csv(path)
    return df


def synthetic_prices(seed=0, start=CFG.data_start, end=CFG.data_end):
    """Random walk prices with regime changes. Used only to test the code offline."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    drift = np.where((idx.year == 2022) | (idx.year == 2020), -0.0006, 0.0005)
    vol = np.where(idx.year == 2020, 0.025, 0.012)
    r = drift + vol * rng.standard_normal(len(idx))
    close = 100 * np.exp(np.cumsum(r))
    volume = rng.lognormal(15, 0.3, len(idx))
    return pd.DataFrame({"Close": close, "Volume": volume}, index=idx)


def _rsi(close, n=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50) / 100          # scaled to 0..1


def build_features(df):
    """Return a DataFrame with the 25 market features, the close price, and the MAs."""
    close, volume = df["Close"], df["Volume"]
    logret = np.log(close / close.shift(1))
    out = pd.DataFrame(index=df.index)
    for i in range(20):
        out[f"ret_lag{i}"] = logret.shift(i)
    out["rsi14"] = _rsi(close)
    ema12, ema26 = close.ewm(span=12, adjust=False).mean(), close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    out["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / close
    ma50 = close.rolling(50).mean()
    out["price_vs_ma50"] = close / ma50 - 1
    out["vol20"] = logret.rolling(20).std() * np.sqrt(252)
    lv = np.log(volume.replace(0, np.nan))
    out["volume_z20"] = (lv - lv.rolling(20).mean()) / lv.rolling(20).std()
    out["close"] = close
    out["ma50"], out["ma200"] = ma50, close.rolling(200).mean()
    return out.dropna()


class Split:
    """One time period of one asset: standardized features and prices as arrays."""

    def __init__(self, feats, prices, dates):
        self.X = feats.astype(np.float32)
        self.P = prices.astype(np.float64)
        self.dates = dates

    def __len__(self):
        return len(self.P)


def make_splits(ticker, synthetic=False, seed=0):
    """Split by time with no shuffling and standardize with training statistics."""
    raw = synthetic_prices(seed) if synthetic else download_prices(ticker)
    f = build_features(raw)
    periods = {"train": CFG.train, "val": CFG.val, "test": CFG.test}
    train = f.loc[CFG.train[0]:CFG.train[1]]
    mu, sd = train[FEATURE_NAMES].mean(), train[FEATURE_NAMES].std().replace(0, 1)
    splits = {}
    for name, (a, b) in periods.items():
        part = f.loc[a:b]
        X = ((part[FEATURE_NAMES] - mu) / sd).clip(-5, 5).values
        splits[name] = Split(X, part["close"].values, part.index)
    return splits, f
