"""Unit tests for Kronos-KR calendar, OHLCV sanitization, and Monte Carlo quantile summarization."""

from __future__ import annotations

from datetime import date
import numpy as np
import pandas as pd

from kronos_kr.calendar_kr import is_krx_trading_day, next_krx_trading_days
from kronos_kr.market_data import _sanitize_ohlcv
from kronos_kr.monte_carlo import summarize_paths
from kronos_kr.publisher import validate_forecast_payload


def test_krx_calendar_skips_weekends_and_holidays() -> None:
    # 2026-12-25 (Christmas, Friday) and 2026-12-31 (KRX year-end holiday) and 2027-01-01 (New Year)
    assert not is_krx_trading_day(date(2026, 12, 25))
    assert not is_krx_trading_day(date(2026, 12, 26))
    assert not is_krx_trading_day(date(2026, 12, 31))
    assert not is_krx_trading_day(date(2027, 1, 1))

    future_days = next_krx_trading_days(date(2026, 12, 24), count=5)
    assert len(future_days) == 5
    strs = [ts.strftime("%Y-%m-%d") for ts in future_days]
    assert "2026-12-25" not in strs
    assert "2026-12-31" not in strs
    assert "2027-01-01" not in strs
    assert all(ts.weekday() < 5 for ts in future_days)


def test_sanitize_ohlcv_repairs_zero_wicks_and_computes_amount() -> None:
    raw = pd.DataFrame(
        [
            {"datetime": "2026-12-02", "open": 0, "high": 0, "low": 0, "close": 55000, "volume": 1000},
            {"datetime": "2026-12-01", "open": 54000, "high": 56000, "low": 53500, "close": 54500, "volume": 2000},
        ]
    )
    clean = _sanitize_ohlcv(raw)
    assert list(clean["datetime"].dt.strftime("%Y-%m-%d")) == ["2026-12-01", "2026-12-02"]
    row2 = clean.iloc[1]
    assert row2["open"] == 55000
    assert row2["high"] == 55000
    assert row2["low"] == 55000
    assert row2["amount"] == 55000 * 1000


def test_summarize_paths_quantile_monotonicity_and_reconciliation() -> None:
    rng = np.random.default_rng(123)
    hist_dates = pd.bdate_range("2026-10-01", periods=40)
    hist_df = pd.DataFrame(
        {
            "datetime": hist_dates,
            "open": np.linspace(70000, 72000, 40),
            "high": np.linspace(70800, 73000, 40),
            "low": np.linspace(69500, 71200, 40),
            "close": np.linspace(70200, 72500, 40),
            "volume": np.full(40, 1_500_000.0),
            "amount": np.full(40, 1.05e11),
        }
    )
    y_ts = next_krx_trading_days(hist_dates[-1], count=20)

    # Simulate 30 paths of shape (30, 20, 6)
    base_close = 72500 + np.cumsum(rng.normal(80, 900, size=(30, 20)), axis=1)
    paths = np.zeros((30, 20, 6), dtype=np.float64)
    paths[:, :, 0] = base_close + rng.normal(0, 200, size=(30, 20))
    paths[:, :, 1] = base_close + np.abs(rng.normal(500, 300, size=(30, 20)))
    paths[:, :, 2] = base_close - np.abs(rng.normal(500, 300, size=(30, 20)))
    paths[:, :, 3] = base_close
    paths[:, :, 4] = rng.uniform(800_000, 2_500_000, size=(30, 20))
    paths[:, :, 5] = paths[:, :, 3] * paths[:, :, 4]

    res = summarize_paths(paths=paths, hist_df=hist_df, y_timestamp=y_ts, decimals=0)
    assert len(res.bands) == 20
    assert len(res.median_candles) == 20
    assert len(res.sample_paths) == 8

    for b in res.bands:
        assert b["low_p10"] <= b["p10"] <= b["p25"] <= b["p50"] <= b["p75"] <= b["p90"] <= b["high_p90"]

    for c in res.median_candles:
        assert c["low"] <= c["open"] <= c["high"]
        assert c["low"] <= c["close"] <= c["high"]

    # Check payload validator passes
    payload = {
        "market_summary": {"total_assets": 1},
        "assets": [
            {
                "id": "005930",
                "history": [{"date": "2026-10-01", "close": 70000}] * 35,
                "forecast_bands": res.bands,
                "metrics": res.metrics,
            }
        ],
    }
    validate_forecast_payload(payload)


def test_kv_cache_matches_uncached_kronos_step_by_step() -> None:
    import torch
    from kronos_kr.kronos_arch.kronos import Kronos
    from kronos_kr.monte_carlo import KronosMonteCarloEngine

    torch.manual_seed(7)
    small_model = Kronos(
        s1_bits=4,
        s2_bits=4,
        n_layers=2,
        d_model=32,
        n_heads=4,
        ff_dim=64,
        ffn_dropout_p=0.0,
        attn_dropout_p=0.0,
        resid_dropout_p=0.0,
        token_dropout_p=0.0,
        learn_te=False,
    ).eval()

    s1_hist = torch.randint(0, 16, (1, 12))
    s2_hist = torch.randint(0, 16, (1, 12))
    stamp = torch.zeros((1, 17, 5))

    # Compare deterministic greedy argmax (top_k=1) between KV-cached and uncached decode_s1/decode_s2
    gen_pre_kv, gen_post_kv = KronosMonteCarloEngine._prefill_and_sample_kv_cached(
        model=small_model,
        s1_single=s1_hist,
        s2_single=s2_hist,
        full_stamp_single=stamp,
        pred_len=5,
        batch_size=2,
        temperature=1.0,
        top_k=1,
        top_p=1.0,
    )

    cur_s1 = s1_hist.repeat(2, 1)
    cur_s2 = s2_hist.repeat(2, 1)
    stamp_b = stamp.repeat(2, 1, 1)
    ref_pre = []
    ref_post = []
    with torch.no_grad():
        for step in range(5):
            L = 12 + step
            s1_logits, ctx = small_model.decode_s1(cur_s1, cur_s2, stamp_b[:, :L, :])
            next_s1 = torch.argmax(s1_logits[:, -1, :], dim=-1, keepdim=True)
            s2_logits = small_model.decode_s2(ctx, next_s1)
            next_s2 = torch.argmax(s2_logits[:, -1, :], dim=-1, keepdim=True)
            ref_pre.append(next_s1)
            ref_post.append(next_s2)
            cur_s1 = torch.cat([cur_s1, next_s1], dim=1)
            cur_s2 = torch.cat([cur_s2, next_s2], dim=1)

    assert torch.equal(gen_pre_kv, torch.cat(ref_pre, dim=1))
    assert torch.equal(gen_post_kv, torch.cat(ref_post, dim=1))

