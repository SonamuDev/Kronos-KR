"""Batch runner, JSON schema validator, and static website publisher."""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
import pandas as pd
import torch

from .calendar_kr import next_krx_trading_days
from .market_data import fetch_korean_asset_daily
from .monte_carlo import KronosMonteCarloEngine

KST = timezone(timedelta(hours=9))


def _check_no_nan_inf(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"Invalid float {obj} at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_no_nan_inf(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _check_no_nan_inf(v, f"{path}[{idx}]")


def validate_forecast_payload(payload: dict) -> None:
    """Validate structural integrity, quantile ordering, and arithmetic consistency."""
    _check_no_nan_inf(payload)
    assets = payload.get("assets", [])
    if not assets:
        raise ValueError("Payload contains 0 assets.")

    summary = payload["market_summary"]
    total = len(assets)
    exp_cnt = sum(1 for a in assets if a["metrics"]["vol_regime"] == "expansion")
    nrm_cnt = sum(1 for a in assets if a["metrics"]["vol_regime"] == "normal")
    cmp_cnt = sum(1 for a in assets if a["metrics"]["vol_regime"] == "compression")
    if (exp_cnt + nrm_cnt + cmp_cnt) != total or summary["total_assets"] != total:
        raise ValueError("Market summary regime counts do not reconcile with asset rows.")

    for asset in assets:
        aid = asset["id"]
        if len(asset["history"]) < 30:
            raise ValueError(f"Asset {aid} has insufficient history bars ({len(asset['history'])})")
        for b in asset["forecast_bands"]:
            if not (b["low_p10"] <= b["p10"] <= b["p25"] <= b["p50"] <= b["p75"] <= b["p90"] <= b["high_p90"]):
                raise ValueError(f"Quantile monotonicity violated for {aid} on {b['date']}: {b}")


def run_universe_forecast(
    config_path: Path,
    output_path: Path,
    device: str | None = None,
    override_samples: int | None = None,
) -> dict:
    """Fetch Korean market data, run Kronos Monte Carlo inference, and save JSON."""
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    inf = cfg["inference"]
    assets_cfg = cfg["assets"]

    total_samples = override_samples or int(inf.get("total_samples", 30))
    chunk_size = int(inf.get("chunk_size", 10))
    lookback_bars = int(inf.get("lookback_bars", 400))
    display_bars = int(inf.get("display_history_bars", 90))
    pred_bars = int(inf.get("pred_bars", 20))
    temperature = float(inf.get("temperature", 1.0))
    top_p = float(inf.get("top_p", 0.9))
    base_seed = int(inf.get("seed", 42))

    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print(f"[Kronos-KR] Loading model={inf['model_id']} tokenizer={inf['tokenizer_id']}...")
    engine = KronosMonteCarloEngine(
        model_id=inf["model_id"],
        tokenizer_id=inf["tokenizer_id"],
        device=device,
        max_context=int(inf.get("max_context", 512)),
    )
    gpu_name = (
        torch.cuda.get_device_name(engine.device)
        if engine.device.type == "cuda"
        else "CPU"
    )
    print(f"[Kronos-KR] Engine ready on {engine.device} ({gpu_name})")

    asset_results: list[dict] = []

    for idx, asset in enumerate(assets_cfg):
        t_asset = time.perf_counter()
        df, source_name = fetch_korean_asset_daily(asset, lookback_bars=lookback_bars)
        y_ts = next_krx_trading_days(df["datetime"].iloc[-1], count=pred_bars)
        decimals = int(asset.get("decimals", 0))

        mc = engine.predict_asset(
            df=df,
            y_timestamp=y_ts,
            decimals=decimals,
            pred_len=pred_bars,
            total_samples=total_samples,
            chunk_size=chunk_size,
            temperature=temperature,
            top_p=top_p,
            seed=base_seed + idx,
        )

        def rnd(val: float) -> float:
            return round(float(val), decimals) if decimals > 0 else float(round(float(val)))

        hist_slice = df.tail(display_bars)
        history_records = [
            {
                "date": pd.Timestamp(row.datetime).strftime("%Y-%m-%d"),
                "open": rnd(row.open),
                "high": rnd(row.high),
                "low": rnd(row.low),
                "close": rnd(row.close),
                "volume": float(round(float(row.volume))),
            }
            for row in hist_slice.itertuples(index=False)
        ]

        dt_sec = round(time.perf_counter() - t_asset, 2)
        m = mc.metrics
        print(
            f"  [{idx + 1:02d}/{len(assets_cfg):02d}] {asset['name']} ({asset['id']}) | "
            f"종가 {m['last_close']:,.{decimals}f}{asset['unit']} -> +20거래일 중앙 {m['target_p50']:,.{decimals}f}{asset['unit']} "
            f"({m['expected_return_pct']:+.2f}%) | 밴드폭 {m['band_width_pct']:.2f}% ({m['vol_regime_label']} {m['vol_regime_ratio']:.2f}x) "
            f"| {dt_sec:.2f}s"
        )

        asset_results.append(
            {
                "id": asset["id"],
                "code": asset["code"],
                "name": asset["name"],
                "market": asset["market"],
                "sector": asset["sector"],
                "kind": asset["kind"],
                "unit": asset["unit"],
                "decimals": decimals,
                "source": source_name,
                "lookback_bars": len(df),
                "pred_bars": pred_bars,
                "metrics": m,
                "history": history_records,
                "forecast_bands": mc.bands,
                "forecast_candles": mc.median_candles,
                "sample_paths": mc.sample_paths,
            }
        )

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(engine.device) / (1024 * 1024), 1)
        if engine.device.type == "cuda"
        else 0.0
    )
    elapsed_sec = round(time.perf_counter() - t0, 2)
    now_kst = datetime.now(KST)

    expansion_count = sum(1 for a in asset_results if a["metrics"]["vol_regime"] == "expansion")
    normal_count = sum(1 for a in asset_results if a["metrics"]["vol_regime"] == "normal")
    compression_count = sum(1 for a in asset_results if a["metrics"]["vol_regime"] == "compression")
    latest_market_date = max(str(a["metrics"]["last_date"]) for a in asset_results)

    # Identify top volatility expansion stock for headline finding
    stocks_only = [a for a in asset_results if a["kind"] == "stock"]
    top_vol_stock = max(stocks_only or asset_results, key=lambda a: float(a["metrics"]["vol_regime_ratio"]))
    most_compressed_stock = min(stocks_only or asset_results, key=lambda a: float(a["metrics"]["vol_regime_ratio"]))

    payload = {
        "schema_version": "1.0",
        "generated_at": now_kst.strftime("%Y-%m-%d %H:%M KST"),
        "generated_at_iso": now_kst.isoformat(),
        "latest_market_date": latest_market_date,
        "engine_meta": {
            "model_id": inf["model_id"],
            "tokenizer_id": inf["tokenizer_id"],
            "parameters": "102.3M",
            "device": str(engine.device),
            "gpu_name": gpu_name,
            "peak_vram_mb": peak_vram_mb,
            "elapsed_sec": elapsed_sec,
            "lookback_bars": lookback_bars,
            "pred_bars": pred_bars,
            "total_samples": total_samples,
            "chunk_size": chunk_size,
            "temperature": temperature,
            "top_p": top_p,
        },
        "market_summary": {
            "total_assets": len(asset_results),
            "index_count": sum(1 for a in asset_results if a["kind"] == "index"),
            "stock_count": len(stocks_only),
            "expansion_count": expansion_count,
            "normal_count": normal_count,
            "compression_count": compression_count,
            "top_expansion_id": top_vol_stock["id"],
            "top_expansion_name": top_vol_stock["name"],
            "top_expansion_ratio": top_vol_stock["metrics"]["vol_regime_ratio"],
            "top_compression_id": most_compressed_stock["id"],
            "top_compression_name": most_compressed_stock["name"],
            "top_compression_ratio": most_compressed_stock["metrics"]["vol_regime_ratio"],
        },
        "assets": asset_results,
    }

    validate_forecast_payload(payload)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[Kronos-KR] Saved verified payload to {output_path} "
        f"(elapsed={elapsed_sec}s, peak_vram={peak_vram_mb} MB)"
    )
    return payload


def publish_to_site_repo(
    forecast_json: Path,
    site_repo_dir: Path,
    git_push: bool = False,
) -> Path:
    """Copy verified forecasts.json into sonamudev-website/data/forecasts.json and optionally push."""
    target = site_repo_dir / "data" / "forecasts.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(forecast_json, target)
    print(f"[Kronos-KR] Synced forecast data -> {target}")

    if git_push:
        payload = json.loads(forecast_json.read_text(encoding="utf-8"))
        stamp = payload.get("latest_market_date", "latest")
        subprocess.run(["git", "add", "data/forecasts.json"], cwd=site_repo_dir, check=True)
        status = subprocess.run(
            ["git", "status", "--porcelain", "data/forecasts.json"],
            cwd=site_repo_dir,
            capture_output=True,
            text=True,
            check=True,
        )
        if status.stdout.strip():
            msg = f"data: 한국 시장 Kronos 확률 밴드 일봉 예측 데이터 갱신 ({stamp})"
            subprocess.run(["git", "commit", "-m", msg], cwd=site_repo_dir, check=True)
            subprocess.run(["git", "push"], cwd=site_repo_dir, check=True)
            print("[Kronos-KR] Committed and pushed forecast update to sonamudev-website.")
        else:
            print("[Kronos-KR] No data diff in site-repo; skipping git commit.")

    return target
