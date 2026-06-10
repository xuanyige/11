"""
Meta-label utilities for T+0 signals.

The T+0 rule/NN engine first finds a potential entry.  This module labels
whether that entry was worth taking by looking at the post-signal path.
"""

import pandas as pd


class T0MetaLabeler:
    """
    Build labels for intraday signal events.

    events columns:
      code, datetime, side, entry_price, plus optional signal features.

    bars columns:
      code, datetime, high, low, close.

    Output label:
      1 = take-profit is reached before stop-loss inside horizon
      0 = otherwise
    """

    def __init__(self,
                 horizon_minutes: int = 60,
                 take_profit: float = 0.012,
                 stop_loss: float = -0.006):
        self.horizon_minutes = horizon_minutes
        self.take_profit = take_profit
        self.stop_loss = stop_loss

    def label(self, events: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
        events = events.copy()
        bars = bars.copy()
        if events.empty:
            events["meta_label"] = []
            return events

        events["code"] = events["code"].astype(str).str.zfill(6)
        bars["code"] = bars["code"].astype(str).str.zfill(6)
        events["datetime"] = pd.to_datetime(events["datetime"])
        bars["datetime"] = pd.to_datetime(bars["datetime"])
        bars = bars.sort_values(["code", "datetime"])

        labels = []
        max_returns = []
        min_returns = []
        exit_reasons = []

        for _, event in events.iterrows():
            code = event["code"]
            start = event["datetime"]
            end = start + pd.Timedelta(minutes=self.horizon_minutes)
            entry = float(event.get("entry_price", event.get("close", 0)))
            if entry <= 0:
                labels.append(0)
                max_returns.append(0.0)
                min_returns.append(0.0)
                exit_reasons.append("bad_entry")
                continue

            path = bars[
                (bars["code"] == code) &
                (bars["datetime"] > start) &
                (bars["datetime"] <= end)
            ].copy()
            if path.empty:
                labels.append(0)
                max_returns.append(0.0)
                min_returns.append(0.0)
                exit_reasons.append("no_path")
                continue

            high_ret = path["high"].astype(float) / entry - 1
            low_ret = path["low"].astype(float) / entry - 1
            hit_tp = high_ret >= self.take_profit
            hit_sl = low_ret <= self.stop_loss

            first_tp = path.loc[hit_tp, "datetime"].min() if hit_tp.any() else pd.NaT
            first_sl = path.loc[hit_sl, "datetime"].min() if hit_sl.any() else pd.NaT

            if pd.notna(first_tp) and (pd.isna(first_sl) or first_tp <= first_sl):
                label = 1
                reason = "take_profit"
            elif pd.notna(first_sl):
                label = 0
                reason = "stop_loss"
            else:
                label = int(path["close"].astype(float).iloc[-1] / entry - 1 > 0)
                reason = "horizon"

            labels.append(label)
            max_returns.append(float(high_ret.max()))
            min_returns.append(float(low_ret.min()))
            exit_reasons.append(reason)

        out = events.copy()
        out["meta_label"] = labels
        out["future_max_return"] = max_returns
        out["future_min_return"] = min_returns
        out["exit_reason"] = exit_reasons
        return out
