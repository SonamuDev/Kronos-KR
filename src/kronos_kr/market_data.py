"""Korean Stock Market (KOSPI / KOSDAQ / KRX Stocks) daily OHLCV fetcher."""

from __future__ import annotations

from datetime import datetime, timedelta
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import requests


NAVER_FCHART_URL = "https://fchart.stock.naver.com/sise.nhn"
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}


def _sanitize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure clean chronological OHLCV + amount with no NaNs or invalid wicks."""
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.tz_localize(None)
    df = df.sort_values("datetime").drop_duplicates(subset=["datetime"], keep="last")

    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0].copy()

    # Repair zero open/high/low bars that occasionally appear on suspended/adjusted historical candles
    for col in ("open", "high", "low"):
        mask = (df[col].isna()) | (df[col] <= 0)
        df.loc[mask, col] = df.loc[mask, "close"]

    df["volume"] = df["volume"].fillna(0.0).clip(lower=0.0)
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    df["amount"] = df["volume"] * ((df["open"] + df["high"] + df["low"] + df["close"]) / 4.0)

    df = df.reset_index(drop=True)
    return df[["datetime", "open", "high", "low", "close", "volume", "amount"]]


def fetch_naver_daily(naver_symbol: str, count: int = 520, timeout: int = 15) -> pd.DataFrame:
    """Fetch adjusted daily OHLCV from Naver Finance KRX chart endpoint."""
    params = {
        "symbol": naver_symbol,
        "timeframe": "day",
        "count": str(max(count, 100)),
        "requestType": "0",
    }
    resp = requests.get(NAVER_FCHART_URL, params=params, headers=DEFAULT_HEADERS, timeout=timeout)
    resp.raise_for_status()

    # Naver fchart XML is EUC-KR / UTF-8 ASCII digits separated by '|'
    text = resp.content.decode("euc-kr", errors="ignore")
    root = ET.fromstring(text)

    rows: list[dict[str, object]] = []
    for item in root.findall(".//item"):
        raw = item.attrib.get("data", "")
        parts = raw.split("|")
        if len(parts) < 6:
            continue
        dt_str, o_str, h_str, l_str, c_str, v_str = parts[:6]
        rows.append(
            {
                "datetime": datetime.strptime(dt_str.strip(), "%Y%m%d"),
                "open": float(o_str),
                "high": float(h_str),
                "low": float(l_str),
                "close": float(c_str),
                "volume": float(v_str),
            }
        )

    if not rows:
        raise RuntimeError(f"Naver chart returned 0 rows for symbol={naver_symbol}")

    return _sanitize_ohlcv(pd.DataFrame(rows))


def fetch_fdr_daily(code: str, count: int = 520) -> pd.DataFrame:
    """Fallback daily OHLCV fetcher using FinanceDataReader."""
    import FinanceDataReader as fdr

    start_date = (datetime.now() - timedelta(days=int(count * 1.8))).strftime("%Y-%m-%d")
    raw = fdr.DataReader(code, start_date)
    if raw is None or raw.empty:
        raise RuntimeError(f"FinanceDataReader returned empty DataFrame for code={code}")

    raw = raw.reset_index()
    col_map = {}
    for c in raw.columns:
        cl = str(c).lower()
        if cl in ("date", "datetime", "index"):
            col_map[c] = "datetime"
        elif cl == "open":
            col_map[c] = "open"
        elif cl == "high":
            col_map[c] = "high"
        elif cl == "low":
            col_map[c] = "low"
        elif cl == "close":
            col_map[c] = "close"
        elif cl in ("volume", "vol"):
            col_map[c] = "volume"

    df = raw.rename(columns=col_map)
    if "volume" not in df.columns:
        df["volume"] = 0.0

    df = _sanitize_ohlcv(df)
    return df.tail(count).reset_index(drop=True)


def fetch_korean_asset_daily(asset: dict, lookback_bars: int = 400) -> tuple[pd.DataFrame, str]:
    """Fetch daily OHLCV for a configured Korean market asset, returning (df, source_name)."""
    request_count = max(lookback_bars + 60, 460)
    naver_symbol = asset.get("naver_symbol") or asset["code"]
    errors: list[str] = []

    try:
        df = fetch_naver_daily(naver_symbol, count=request_count)
        if len(df) >= 60:
            return df.tail(lookback_bars).reset_index(drop=True), "KRX/Naver"
    except Exception as exc:
        errors.append(f"Naver({naver_symbol}): {exc}")

    try:
        df = fetch_fdr_daily(asset["code"], count=request_count)
        if len(df) >= 60:
            return df.tail(lookback_bars).reset_index(drop=True), "FinanceDataReader"
    except Exception as exc:
        errors.append(f"FDR({asset['code']}): {exc}")

    raise RuntimeError(f"Failed to fetch {asset['name']} ({asset['code']}): {'; '.join(errors)}")
