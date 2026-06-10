# -*- coding: utf-8 -*-
"""
Per-stock T+0 rule threshold optimizer.

This module searches interpretable thresholds for the existing T0Predictor
rules instead of replacing them with a black-box model.  The saved artifact is
readable JSON and can be loaded by T0Predictor as stock-specific overrides.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from config.settings import OUTPUT_MODELS_DIR
from src.data_cache import fetch_5min
from src.t0_predictor import T0Predictor


THRESHOLD_DIR = os.path.join(OUTPUT_MODELS_DIR, "rule_thresholds")


DEFAULT_RULE_THRESHOLDS = {
    "rsi_low": 22.0,
    "rsi_high": 78.0,
    "volume_spike": 3.0,
    "vwap_bias": 0.035,
    "day_zone": 0.12,
    "streak": 6,
    "buy_threshold": 0.12,
    "sell_threshold": -0.22,
}


def threshold_path(code: str) -> str:
    return os.path.join(THRESHOLD_DIR, f"{str(code).zfill(6)}_thresholds.json")


def load_stock_thresholds(code: str) -> dict | None:
    path = threshold_path(code)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if not meta.get("usable", False):
        return None
    return meta.get("thresholds")


@dataclass
class ThresholdSearchConfig:
    lookback_days: int = 120
    n_trials: int = 120
    n_splits: int = 3
    min_trade_interval: int = 3
    commission: float = 0.0003
    slippage: float = 0.0001
    stamp_duty: float = 0.0005
    seed: int = 42


class RuleThresholdOptimizer:
    """Search stock-specific thresholds for T0 rule scoring."""

    def __init__(self, code: str, config: ThresholdSearchConfig | None = None):
        self.code = str(code).zfill(6)
        self.config = config or ThresholdSearchConfig()
        self.bars: pd.DataFrame | None = None
        self.candidates: list[dict] = []
        self.metadata: dict = {}

    def load_bars(self) -> pd.DataFrame:
        raw = fetch_5min(self.code, lookback_days=self.config.lookback_days)
        df = raw.copy()
        df["datetime"] = pd.to_datetime(df["datetime"])
        for col in ["open", "high", "low", "close", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["datetime", "close"]).sort_values("datetime").reset_index(drop=True)

        t0 = T0Predictor(symbol=self.code, lookback_days=self.config.lookback_days, load_stock_thresholds=False)
        t0.df = df
        t0._build_multiframe()
        t0.compute_all()
        self.bars = t0.df.copy().replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return self.bars

    def _candidate_space(self) -> list[dict]:
        rng = random.Random(self.config.seed)
        base = dict(DEFAULT_RULE_THRESHOLDS)
        candidates = [base]

        conservative = dict(base)
        conservative.update({
            "rsi_low": 20.0,
            "rsi_high": 80.0,
            "volume_spike": 3.8,
            "vwap_bias": 0.045,
            "day_zone": 0.10,
            "streak": 7,
            "buy_threshold": 0.16,
            "sell_threshold": -0.30,
        })
        candidates.append(conservative)

        active = dict(base)
        active.update({
            "rsi_low": 28.0,
            "rsi_high": 72.0,
            "volume_spike": 2.2,
            "vwap_bias": 0.025,
            "day_zone": 0.18,
            "streak": 4,
            "buy_threshold": 0.08,
            "sell_threshold": -0.16,
        })
        candidates.append(active)

        for _ in range(max(0, self.config.n_trials - len(candidates))):
            rsi_low = rng.choice([18, 20, 22, 24, 26, 28, 30, 32])
            rsi_high = rng.choice([68, 70, 72, 74, 76, 78, 80, 82, 84])
            if rsi_low >= rsi_high - 30:
                rsi_high = min(86, rsi_low + 42)
            buy_threshold = rng.choice([0.06, 0.08, 0.10, 0.12, 0.16, 0.20, 0.25])
            sell_threshold = -rng.choice([0.12, 0.16, 0.20, 0.25, 0.30, 0.35, 0.42])
            candidates.append({
                "rsi_low": float(rsi_low),
                "rsi_high": float(rsi_high),
                "volume_spike": float(rng.choice([1.8, 2.2, 2.6, 3.0, 3.5, 4.0, 5.0])),
                "vwap_bias": float(rng.choice([0.015, 0.02, 0.025, 0.03, 0.035, 0.045, 0.055])),
                "day_zone": float(rng.choice([0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.25])),
                "streak": int(rng.choice([3, 4, 5, 6, 7, 8, 10])),
                "buy_threshold": float(buy_threshold),
                "sell_threshold": float(sell_threshold),
            })
        # Deduplicate while preserving order.
        seen = set()
        unique = []
        for c in candidates:
            key = tuple(sorted(c.items()))
            if key not in seen:
                seen.add(key)
                unique.append(c)
        self.candidates = unique
        return unique

    def _simulate(self, bars: pd.DataFrame, thresholds: dict) -> dict:
        if len(bars) < 80:
            return {"objective": -np.inf, "trades": 0, "total_return": 0.0, "buy_hold_return": 0.0}

        scorer = T0Predictor(symbol=self.code, lookback_days=self.config.lookback_days,
                             threshold_overrides=thresholds, load_stock_thresholds=False)
        current_weight = 0.0
        pending_weight = 0.0
        equity = 1.0
        bench = 1.0
        rows = []
        last_trade_i = -10_000

        for i in range(1, len(bars) - 1):
            prev = bars.iloc[i - 1]
            row = bars.iloc[i]
            nxt = bars.iloc[i + 1]
            current_weight = pending_weight
            scores = scorer.score(row, prev)
            _, _, _, norm = scorer._compute_total(scores)

            target_weight = current_weight
            if norm >= thresholds["buy_threshold"]:
                target_weight = 1.0
            elif norm <= thresholds["sell_threshold"]:
                target_weight = 0.0

            if abs(target_weight - current_weight) > 1e-9 and i - last_trade_i < self.config.min_trade_interval:
                target_weight = current_weight

            bar_ret = float(nxt["close"] / row["close"] - 1) if row["close"] > 0 else 0.0
            buy_turnover = max(target_weight - current_weight, 0.0)
            sell_turnover = max(current_weight - target_weight, 0.0)
            cost = (
                (buy_turnover + sell_turnover) * (self.config.commission + self.config.slippage)
                + sell_turnover * self.config.stamp_duty
            )
            strategy_ret = current_weight * bar_ret - cost
            equity *= 1 + strategy_ret
            bench *= 1 + bar_ret
            rows.append({
                "score": float(norm),
                "weight": float(current_weight),
                "target_weight": float(target_weight),
                "bar_return": bar_ret,
                "strategy_return": strategy_ret,
                "cost": cost,
            })
            if abs(target_weight - current_weight) > 1e-9:
                last_trade_i = i
            pending_weight = target_weight

        r = pd.DataFrame(rows)
        if r.empty:
            return {"objective": -np.inf, "trades": 0, "total_return": 0.0, "buy_hold_return": 0.0}

        eq = (1 + r["strategy_return"]).cumprod()
        drawdown = (eq / eq.expanding().max() - 1).min()
        trades = int((r["target_weight"].diff().abs() > 0).sum())
        total_return = float(equity - 1)
        buy_hold_return = float(bench - 1)
        excess = total_return - buy_hold_return
        avg_weight = float(r["weight"].mean())
        active_ratio = float((r["weight"] > 0).mean())

        buy_signals = r[r["score"] >= thresholds["buy_threshold"]]
        sell_signals = r[r["score"] <= thresholds["sell_threshold"]]
        buy_next = float(buy_signals["bar_return"].mean()) if len(buy_signals) else 0.0
        sell_next = float(sell_signals["bar_return"].mean()) if len(sell_signals) else 0.0
        signal_edge = buy_next - sell_next

        # Prefer excess return, but penalize excessive turnover and deep drawdown.
        objective = excess + 0.25 * signal_edge - 0.20 * abs(min(0.0, drawdown)) - 0.0002 * trades
        return {
            "objective": float(objective),
            "total_return": total_return,
            "buy_hold_return": buy_hold_return,
            "excess_return": float(excess),
            "max_drawdown": float(drawdown),
            "trades": trades,
            "avg_weight": avg_weight,
            "active_ratio": active_ratio,
            "buy_signal_next_return": buy_next,
            "sell_signal_next_return": sell_next,
            "signal_edge": float(signal_edge),
            "bars": int(len(r)),
        }

    def _walk_forward(self, bars: pd.DataFrame, candidates: list[dict]) -> tuple[dict, list[dict]]:
        dates = sorted(pd.to_datetime(bars["datetime"]).dt.date.unique())
        if len(dates) < self.config.n_splits + 3:
            metrics = []
            scored = [(self._simulate(bars, c), c) for c in candidates]
            best_m, best_c = max(scored, key=lambda x: x[0]["objective"])
            metrics.append({"fold": 1, "train": best_m, "test": best_m, "thresholds": best_c})
            return best_c, metrics

        folds = TimeSeriesSplit(n_splits=min(self.config.n_splits, len(dates) - 2))
        fold_rows = []
        selected = []
        for fold, (tr_idx, te_idx) in enumerate(folds.split(dates), 1):
            train_dates = {dates[i] for i in tr_idx}
            test_dates = {dates[i] for i in te_idx}
            train_bars = bars[pd.to_datetime(bars["datetime"]).dt.date.isin(train_dates)]
            test_bars = bars[pd.to_datetime(bars["datetime"]).dt.date.isin(test_dates)]
            scored = [(self._simulate(train_bars, c), c) for c in candidates]
            train_m, best_c = max(scored, key=lambda x: x[0]["objective"])
            test_m = self._simulate(test_bars, best_c)
            selected.append(best_c)
            fold_rows.append({
                "fold": fold,
                "train_start": str(min(train_dates)),
                "train_end": str(max(train_dates)),
                "test_start": str(min(test_dates)),
                "test_end": str(max(test_dates)),
                "train": train_m,
                "test": test_m,
                "thresholds": best_c,
            })

        # Final thresholds are selected on all data, not averaged, so they stay interpretable.
        scored_all = [(self._simulate(bars, c), c) for c in candidates]
        _, best_all = max(scored_all, key=lambda x: x[0]["objective"])
        return best_all, fold_rows

    @staticmethod
    def _summary(fold_rows: list[dict]) -> dict:
        tests = [r["test"] for r in fold_rows]
        df = pd.DataFrame(tests)
        return {
            "test_objective": float(df["objective"].mean()),
            "test_total_return": float(df["total_return"].mean()),
            "test_buy_hold_return": float(df["buy_hold_return"].mean()),
            "test_excess_return": float(df["excess_return"].mean()),
            "test_max_drawdown": float(df["max_drawdown"].mean()),
            "test_trades": float(df["trades"].mean()),
            "test_signal_edge": float(df["signal_edge"].mean()),
            "test_active_ratio": float(df["active_ratio"].mean()),
            "folds_positive_excess": float((df["excess_return"] > 0).mean()),
        }

    def train(self, save: bool = True) -> dict:
        print(f"[阈值优化] {self.code} lookback={self.config.lookback_days}d trials={self.config.n_trials}")
        bars = self.load_bars()
        if len(bars) < 200:
            raise RuntimeError(f"{self.code} 分时样本不足: {len(bars)}")
        candidates = self._candidate_space()
        best, fold_rows = self._walk_forward(bars, candidates)
        final_metrics = self._simulate(bars, best)
        cv_summary = self._summary(fold_rows)

        usable = (
            cv_summary["test_excess_return"] > 0 and
            cv_summary["folds_positive_excess"] >= 0.50 and
            cv_summary["test_signal_edge"] >= -0.0002
        )
        self.metadata = {
            "code": self.code,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "usable": bool(usable),
            "reason": "cv_positive" if usable else "cv_not_better_than_default_or_hold",
            "config": self.config.__dict__,
            "thresholds": best,
            "cv": fold_rows,
            "cv_summary": cv_summary,
            "final_in_sample": final_metrics,
            "default_in_sample": self._simulate(bars, dict(DEFAULT_RULE_THRESHOLDS)),
        }
        if save:
            self.save()
        print(f"  usable={usable}, cv_excess={cv_summary['test_excess_return']:+.2%}, "
              f"signal_edge={cv_summary['test_signal_edge']:+.4%}, "
              f"trades={cv_summary['test_trades']:.1f}")
        print(f"  thresholds={best}")
        return self.metadata

    def save(self):
        os.makedirs(THRESHOLD_DIR, exist_ok=True)
        path = threshold_path(self.code)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)
        return path


def train_many(codes: list[str], **kwargs) -> list[dict]:
    out = []
    config = ThresholdSearchConfig(**kwargs)
    for code in codes:
        out.append(RuleThresholdOptimizer(code, config=config).train(save=True))
    return out

