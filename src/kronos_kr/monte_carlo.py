"""VRAM-safe Chunked Monte Carlo Inference & Quantile Band Analytics for Kronos."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch

from .kronos_arch.kronos import (
    Kronos,
    KronosTokenizer,
    calc_time_stamps,
    sample_from_logits,
)

PRICE_COLS = ["open", "high", "low", "close"]
ALL_COLS = ["open", "high", "low", "close", "volume", "amount"]


@dataclass
class MonteCarloResult:
    """Full stochastic forecast distribution for one asset."""

    paths: np.ndarray  # shape: (total_samples, pred_len, 6)
    dates: list[str]
    median_candles: list[dict[str, float | str]]
    bands: list[dict[str, float | str]]
    sample_paths: list[list[float]]
    metrics: dict[str, float | int | str]


def summarize_paths(
    paths: np.ndarray,
    hist_df: pd.DataFrame,
    y_timestamp: pd.Series,
    decimals: int = 0,
) -> MonteCarloResult:
    """Compute quantile bands, representative trajectories, and volatility regime metrics."""
    if paths.ndim != 3 or paths.shape[2] < 5:
        raise ValueError(f"Expected paths shape (N, T, >=5), got {paths.shape}")

    clean = paths.copy().astype(np.float64)
    # Enforce candlestick geometric invariants per path and step
    p_max = np.maximum.reduce([clean[:, :, 0], clean[:, :, 1], clean[:, :, 2], clean[:, :, 3]])
    p_min = np.minimum.reduce([clean[:, :, 0], clean[:, :, 1], clean[:, :, 2], clean[:, :, 3]])
    clean[:, :, 1] = np.maximum(p_max, 1e-4)
    clean[:, :, 2] = np.maximum(p_min, 1e-4)
    clean[:, :, 0] = np.clip(clean[:, :, 0], clean[:, :, 2], clean[:, :, 1])
    clean[:, :, 3] = np.clip(clean[:, :, 3], clean[:, :, 2], clean[:, :, 1])
    clean[:, :, 4] = np.maximum(clean[:, :, 4], 0.0)

    n_samples, pred_len, _ = clean.shape
    dates = [pd.Timestamp(ts).strftime("%Y-%m-%d") for ts in y_timestamp]

    def rnd(val: float) -> float:
        v = float(val)
        return round(v, decimals) if decimals > 0 else float(round(v))

    closes = clean[:, :, 3]  # (N, T)
    highs = clean[:, :, 1]
    lows = clean[:, :, 2]
    opens = clean[:, :, 0]
    vols = clean[:, :, 4]

    q_close = np.percentile(closes, [10, 25, 50, 75, 90], axis=0)  # (5, T)
    mean_close = np.mean(closes, axis=0)
    q_low10 = np.percentile(lows, 10, axis=0)
    q_high90 = np.percentile(highs, 90, axis=0)

    bands: list[dict[str, float | str]] = []
    median_candles: list[dict[str, float | str]] = []

    for t in range(pred_len):
        c10, c25, c50, c75, c90 = (rnd(q_close[k, t]) for k in range(5))
        # Ensure monotonicity after rounding
        c25 = max(c10, c25)
        c50 = max(c25, c50)
        c75 = max(c50, c75)
        c90 = max(c75, c90)
        l10 = min(c10, rnd(q_low10[t]))
        h90 = max(c90, rnd(q_high90[t]))

        bands.append(
            {
                "date": dates[t],
                "p10": c10,
                "p25": c25,
                "p50": c50,
                "mean": rnd(mean_close[t]),
                "p75": c75,
                "p90": c90,
                "low_p10": l10,
                "high_p90": h90,
            }
        )

        med_o = rnd(np.median(opens[:, t]))
        med_c = c50
        med_h = max(med_o, med_c, rnd(np.median(highs[:, t])))
        med_l = min(med_o, med_c, rnd(np.median(lows[:, t])))
        med_v = float(round(np.median(vols[:, t])))
        median_candles.append(
            {
                "date": dates[t],
                "open": med_o,
                "high": med_h,
                "low": med_l,
                "close": med_c,
                "volume": med_v,
            }
        )

    # Pick up to 8 representative paths ordered by terminal close so the chart can overlay paths
    terminal_order = np.argsort(closes[:, -1])
    pick_indices = np.linspace(0, n_samples - 1, num=min(8, n_samples), dtype=int)
    sample_paths = [
        [rnd(v) for v in closes[terminal_order[idx], :]]
        for idx in pick_indices
    ]

    # Reconciled summary metrics from rounded display figures where applicable
    last_close = rnd(float(hist_df["close"].iloc[-1]))
    prev_close = rnd(float(hist_df["close"].iloc[-2])) if len(hist_df) >= 2 else last_close
    day_change = round(last_close - prev_close, decimals) if decimals > 0 else float(round(last_close - prev_close))
    day_change_pct = round((day_change / prev_close) * 100.0, 2) if prev_close > 0 else 0.0

    target_p50 = float(bands[-1]["p50"])
    band_low_p10 = float(bands[-1]["p10"])
    band_high_p90 = float(bands[-1]["p90"])

    expected_change = round(target_p50 - last_close, decimals) if decimals > 0 else float(round(target_p50 - last_close))
    expected_return_pct = round((expected_change / last_close) * 100.0, 2) if last_close > 0 else 0.0
    band_width = round(band_high_p90 - band_low_p10, decimals) if decimals > 0 else float(round(band_high_p90 - band_low_p10))
    band_width_pct = round((band_width / last_close) * 100.0, 2) if last_close > 0 else 0.0

    # Trailing 20-day historical price corridor (high-low range relative to last_close)
    recent_20 = hist_df.tail(min(20, len(hist_df)))
    hist_high_20 = float(recent_20["high"].max())
    hist_low_20 = float(recent_20["low"].min())
    hist_range_20d_pct = round(((hist_high_20 - hist_low_20) / last_close) * 100.0, 2) if last_close > 0 else 0.0

    # Forecast 20D full corridor width (max p90 - min p10 across the 20-day horizon) vs historical 20D range
    forecast_corridor_high = max(float(b["p90"]) for b in bands)
    forecast_corridor_low = min(float(b["p10"]) for b in bands)
    forecast_corridor_pct = (
        round(((forecast_corridor_high - forecast_corridor_low) / last_close) * 100.0, 2)
        if last_close > 0
        else 0.0
    )

    vol_regime_ratio = round(forecast_corridor_pct / max(hist_range_20d_pct, 0.5), 2)
    if vol_regime_ratio >= 1.15:
        vol_regime = "expansion"
        vol_regime_label = "변동성 확장"
    elif vol_regime_ratio <= 0.85:
        vol_regime = "compression"
        vol_regime_label = "변동성 수렴"
    else:
        vol_regime = "normal"
        vol_regime_label = "보합 국면"

    upside_count = int(np.sum(closes[:, -1] > float(hist_df["close"].iloc[-1])))
    upside_prob_pct = round((upside_count / n_samples) * 100.0, 1)

    metrics: dict[str, float | int | str] = {
        "last_date": pd.Timestamp(hist_df["datetime"].iloc[-1]).strftime("%Y-%m-%d"),
        "target_date": dates[-1],
        "last_close": last_close,
        "prev_close": prev_close,
        "day_change": day_change,
        "day_change_pct": day_change_pct,
        "target_p50": target_p50,
        "expected_change": expected_change,
        "expected_return_pct": expected_return_pct,
        "band_low_p10": band_low_p10,
        "band_high_p90": band_high_p90,
        "band_width": band_width,
        "band_width_pct": band_width_pct,
        "hist_range_20d_pct": hist_range_20d_pct,
        "forecast_corridor_pct": forecast_corridor_pct,
        "vol_regime_ratio": vol_regime_ratio,
        "vol_regime": vol_regime,
        "vol_regime_label": vol_regime_label,
        "upside_count": upside_count,
        "total_samples": n_samples,
        "upside_prob_pct": upside_prob_pct,
    }

    return MonteCarloResult(
        paths=clean,
        dates=dates,
        median_candles=median_candles,
        bands=bands,
        sample_paths=sample_paths,
        metrics=metrics,
    )


class KronosMonteCarloEngine:
    """Chunked GPU/CPU Monte Carlo inference wrapper around NeoQuasar/Kronos."""

    def __init__(
        self,
        model_id: str = "NeoQuasar/Kronos-base",
        tokenizer_id: str = "NeoQuasar/Kronos-Tokenizer-base",
        device: str | None = None,
        max_context: int = 512,
        clip: float = 5.0,
    ) -> None:
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model_id = model_id
        self.tokenizer_id = tokenizer_id
        self.max_context = max_context
        self.clip = clip

        self.tokenizer = KronosTokenizer.from_pretrained(tokenizer_id).to(self.device).eval()
        self.model = Kronos.from_pretrained(model_id).to(self.device).eval()

    @torch.no_grad()
    def sample_paths(
        self,
        df: pd.DataFrame,
        x_timestamp: pd.Series,
        y_timestamp: pd.Series,
        pred_len: int = 20,
        total_samples: int = 30,
        chunk_size: int = 10,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.9,
        seed: int | None = 42,
    ) -> np.ndarray:
        """Generate `total_samples` stochastic K-line trajectories in VRAM-safe chunks."""
        work = df.copy()
        if "volume" not in work.columns:
            work["volume"] = 0.0
        if "amount" not in work.columns:
            work["amount"] = work["volume"] * work[PRICE_COLS].mean(axis=1)

        x_raw = work[ALL_COLS].values.astype(np.float32)
        if np.isnan(x_raw).any() or np.isinf(x_raw).any():
            raise ValueError("Input OHLCV contains NaN or Inf values.")

        x_mean = np.mean(x_raw, axis=0)
        x_std = np.std(x_raw, axis=0)
        x_norm = np.clip((x_raw - x_mean) / (x_std + 1e-5), -self.clip, self.clip)

        x_stamp_np = calc_time_stamps(pd.to_datetime(x_timestamp)).values.astype(np.float32)
        y_stamp_np = calc_time_stamps(pd.to_datetime(y_timestamp)).values.astype(np.float32)
        if len(y_stamp_np) != pred_len:
            raise ValueError(f"y_timestamp length ({len(y_stamp_np)}) != pred_len ({pred_len})")

        if seed is not None:
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)

        # Encode historical context once (batch_size=1) to minimize VRAM footprint
        x_single = torch.from_numpy(x_norm[np.newaxis, :, :]).to(self.device)
        s1_single, s2_single = self.tokenizer.encode(x_single, half=True)
        initial_seq_len = s1_single.size(1)
        total_seq_len = initial_seq_len + pred_len

        full_stamp_single = torch.from_numpy(
            np.concatenate([x_stamp_np, y_stamp_np], axis=0)[np.newaxis, :, :]
        ).to(self.device)

        collected: list[np.ndarray] = []
        remaining = total_samples

        while remaining > 0:
            cur_batch = min(chunk_size, remaining)
            s1_hist = s1_single.repeat(cur_batch, 1)
            s2_hist = s2_single.repeat(cur_batch, 1)
            full_stamp = full_stamp_single.repeat(cur_batch, 1, 1)

            generated_pre = s1_hist.new_empty(cur_batch, pred_len)
            generated_post = s2_hist.new_empty(cur_batch, pred_len)

            pre_buffer = s1_hist.new_zeros(cur_batch, self.max_context)
            post_buffer = s2_hist.new_zeros(cur_batch, self.max_context)
            buffer_len = min(initial_seq_len, self.max_context)
            start_idx = max(0, initial_seq_len - self.max_context)
            pre_buffer[:, :buffer_len] = s1_hist[:, start_idx : start_idx + buffer_len]
            post_buffer[:, :buffer_len] = s2_hist[:, start_idx : start_idx + buffer_len]

            for step in range(pred_len):
                current_seq_len = initial_seq_len + step
                window_len = min(current_seq_len, self.max_context)

                if current_seq_len <= self.max_context:
                    in_s1 = pre_buffer[:, :window_len]
                    in_s2 = post_buffer[:, :window_len]
                else:
                    in_s1 = pre_buffer
                    in_s2 = post_buffer

                ctx_end = current_seq_len
                ctx_start = max(0, ctx_end - self.max_context)
                cur_stamp = full_stamp[:, ctx_start:ctx_end, :].contiguous()

                s1_logits, context = self.model.decode_s1(in_s1, in_s2, cur_stamp)
                sample_pre = sample_from_logits(
                    s1_logits[:, -1, :],
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    sample_logits=True,
                )

                s2_logits = self.model.decode_s2(context, sample_pre)
                sample_post = sample_from_logits(
                    s2_logits[:, -1, :],
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    sample_logits=True,
                )

                generated_pre[:, step] = sample_pre.squeeze(-1)
                generated_post[:, step] = sample_post.squeeze(-1)

                if current_seq_len < self.max_context:
                    pre_buffer[:, current_seq_len] = sample_pre.squeeze(-1)
                    post_buffer[:, current_seq_len] = sample_post.squeeze(-1)
                else:
                    pre_buffer = torch.roll(pre_buffer, shifts=-1, dims=1)
                    post_buffer = torch.roll(post_buffer, shifts=-1, dims=1)
                    pre_buffer[:, -1] = sample_pre.squeeze(-1)
                    post_buffer[:, -1] = sample_post.squeeze(-1)

            full_pre = torch.cat([s1_hist, generated_pre], dim=1)
            full_post = torch.cat([s2_hist, generated_post], dim=1)
            decode_start = max(0, total_seq_len - self.max_context)
            decoded = self.tokenizer.decode(
                [
                    full_pre[:, decode_start:total_seq_len].contiguous(),
                    full_post[:, decode_start:total_seq_len].contiguous(),
                ],
                half=True,
            )
            pred_chunk_norm = decoded[:, -pred_len:, :].cpu().numpy()
            pred_chunk = pred_chunk_norm * (x_std + 1e-5) + x_mean
            collected.append(pred_chunk)
            remaining -= cur_batch

            del decoded, full_pre, full_post, pre_buffer, post_buffer

        return np.concatenate(collected, axis=0)

    def predict_asset(
        self,
        df: pd.DataFrame,
        y_timestamp: pd.Series,
        decimals: int = 0,
        pred_len: int = 20,
        total_samples: int = 30,
        chunk_size: int = 10,
        temperature: float = 1.0,
        top_p: float = 0.9,
        seed: int | None = 42,
    ) -> MonteCarloResult:
        paths = self.sample_paths(
            df=df,
            x_timestamp=df["datetime"],
            y_timestamp=y_timestamp,
            pred_len=pred_len,
            total_samples=total_samples,
            chunk_size=chunk_size,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )
        return summarize_paths(paths=paths, hist_df=df, y_timestamp=y_timestamp, decimals=decimals)
