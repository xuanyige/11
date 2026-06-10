# -*- coding: utf-8 -*-
"""
日线 + 分时风险控制回测
======================

轻量版目标：
- 默认持有底仓
- 5min 分时出现明显风险信号时降仓
- 分时转强后恢复仓位
- 不逐根拉逐笔成交，不逐根跑 NN，避免回测过慢
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.data_cache import fetch_5min
from src.order_flow import attach_order_flow_features
from src.t0_predictor import T0Predictor


class IntradayRiskBacktest:
    """5min 分时风险控制覆盖层回测。"""

    def __init__(self,
                 code: str,
                 lookback_days: int = 60,
                 reduce_weight: float = 0.5,
                 commission: float = 0.0003,
                 slippage: float = 0.0001,
                 stamp_duty: float = 0.0005,
                 use_order_flow_history: bool = True,
                 profile: str = "conservative",
                 min_trade_interval: int = 3):
        self.code = str(code).zfill(6)
        self.lookback_days = lookback_days
        self.reduce_weight = reduce_weight
        self.commission = commission
        self.slippage = slippage
        self.stamp_duty = stamp_duty
        self.use_order_flow_history = use_order_flow_history
        self.profile = profile
        self.min_trade_interval = min_trade_interval

        self.bars = None
        self.results = None
        self.equity = None
        self.benchmark = None
        self.metrics = {}

    def run(self) -> dict:
        print(f"[分时回测] {self.code} lookback={self.lookback_days}d")
        bars = fetch_5min(self.code, lookback_days=self.lookback_days)
        bars = self._prepare_bars(bars)
        if len(bars) < 100:
            raise RuntimeError(f"分时样本不足: {len(bars)}")

        self.bars = bars
        self._simulate()
        self._compute_metrics()
        return self.metrics

    def _prepare_bars(self, raw: pd.DataFrame) -> pd.DataFrame:
        df = raw.copy()
        df["datetime"] = pd.to_datetime(df["datetime"])
        for col in ["open", "high", "low", "close", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["datetime", "close"]).sort_values("datetime").reset_index(drop=True)

        t0 = T0Predictor(symbol=self.code, lookback_days=self.lookback_days)
        t0.df = df
        t0._build_multiframe()
        t0.compute_all()
        df = t0.df.copy()

        if self.use_order_flow_history:
            df = attach_order_flow_features(df, self.code)

        daily = df.set_index("datetime").resample("1D")["close"].last().dropna()
        daily_ctx = pd.DataFrame({"daily_close": daily})
        daily_ctx["daily_ema20"] = daily_ctx["daily_close"].ewm(span=20, adjust=False).mean()
        daily_ctx["daily_ema60"] = daily_ctx["daily_close"].ewm(span=60, adjust=False).mean()
        daily_ctx["daily_weak"] = (
            (daily_ctx["daily_close"] < daily_ctx["daily_ema20"]) &
            (daily_ctx["daily_ema20"] < daily_ctx["daily_ema60"])
        )
        daily_ctx = daily_ctx.reset_index().rename(columns={"datetime": "date"})
        daily_ctx["date"] = daily_ctx["date"].dt.date
        df["date"] = df["datetime"].dt.date
        df = df.merge(daily_ctx[["date", "daily_weak"]], on="date", how="left")
        df["daily_weak"] = df["daily_weak"].fillna(False)
        return df.reset_index(drop=True)

    def _bar_signal_score(self, row: pd.Series, prev: pd.Series, scorer: T0Predictor) -> tuple[str, float, dict]:
        scores = scorer.score(row, prev)
        if any(c.startswith("of_") for c in row.index):
            flow = {
                "tick_count_diff_ratio": float(row.get("of_tick_count_diff_ratio", 0) or 0),
                "active_amount_diff_ratio": float(row.get("of_active_amount_diff_ratio", 0) or 0),
                "large_amount_diff_ratio": float(row.get("of_large_amount_diff_ratio", 0) or 0),
            }
            T0Predictor._apply_order_flow_scores(scores, flow)
        sig, _, _, norm = scorer._compute_total(scores)
        return sig, float(norm), scores

    def _target_weight(self, sig: str, norm: float, daily_weak: bool, current_weight: float) -> float:
        max_weight = self.reduce_weight if daily_weak else 1.0
        if self.profile == "balanced":
            if sig == "STRONG SELL" or norm <= -0.35:
                return 0.0
            if sig == "SELL" or norm <= -0.18:
                return min(self.reduce_weight, max_weight)
            if sig in ("BUY", "STRONG BUY") or norm >= 0.12:
                return max_weight
            return min(current_weight, max_weight)

        if self.profile == "conservative":
            # 默认尽量不打断强趋势，只在日线偏弱或分时极弱时降仓。
            if daily_weak and (sig == "STRONG SELL" or norm <= -0.30):
                return 0.0
            if sig == "STRONG SELL" and norm <= -0.42:
                return self.reduce_weight
            if daily_weak and (sig == "SELL" or norm <= -0.22):
                return min(self.reduce_weight, max_weight)
            if sig in ("BUY", "STRONG BUY") or norm >= 0.08:
                return max_weight
            return min(current_weight, max_weight)

        raise ValueError(f"未知分时风险控制 profile: {self.profile}")

    def _simulate(self):
        df = self.bars
        scorer = T0Predictor(symbol=self.code, lookback_days=self.lookback_days)

        equity = [1.0]
        bench = [1.0]
        rows = []
        current_weight = 1.0
        pending_weight = 1.0
        last_trade_i = -10_000

        for i in range(1, len(df) - 1):
            prev = df.iloc[i - 1]
            row = df.iloc[i]
            nxt = df.iloc[i + 1]

            current_weight = pending_weight
            sig, norm, _ = self._bar_signal_score(row, prev, scorer)
            target_weight = self._target_weight(
                sig,
                norm,
                bool(row.get("daily_weak", False)),
                current_weight,
            )
            if (
                abs(target_weight - current_weight) > 1e-9 and
                i - last_trade_i < self.min_trade_interval and
                not (sig == "STRONG SELL" and norm <= -0.45)
            ):
                target_weight = current_weight

            bar_ret = float(nxt["close"] / row["close"] - 1) if row["close"] > 0 else 0.0
            buy_turnover = max(target_weight - current_weight, 0.0)
            sell_turnover = max(current_weight - target_weight, 0.0)
            cost = (
                (buy_turnover + sell_turnover) * (self.commission + self.slippage) +
                sell_turnover * self.stamp_duty
            )
            strategy_ret = current_weight * bar_ret - cost
            equity.append(equity[-1] * (1 + strategy_ret))
            bench.append(bench[-1] * (1 + bar_ret))

            rows.append({
                "datetime": row["datetime"],
                "close": float(row["close"]),
                "signal": sig,
                "score": norm,
                "weight": current_weight,
                "target_weight": target_weight,
                "bar_return": bar_ret,
                "strategy_return": strategy_ret,
                "cost": cost,
                "daily_weak": bool(row.get("daily_weak", False)),
            })
            if abs(target_weight - current_weight) > 1e-9:
                last_trade_i = i
            pending_weight = target_weight

        self.results = pd.DataFrame(rows)
        self.equity = pd.Series(equity[1:], name="strategy_equity")
        self.benchmark = pd.Series(bench[1:], name="buy_hold_equity")

    def _compute_metrics(self):
        if self.results is None or self.results.empty:
            self.metrics = {}
            return
        strategy_total = float(self.equity.iloc[-1] - 1)
        buy_hold = float(self.benchmark.iloc[-1] - 1)
        dd = (self.equity - self.equity.expanding().max()) / self.equity.expanding().max()
        bench_dd = (self.benchmark - self.benchmark.expanding().max()) / self.benchmark.expanding().max()
        weights = self.results["target_weight"].fillna(1.0)
        trades = int((weights.diff().abs() > 0).sum())
        self.metrics = {
            "code": self.code,
            "bars": int(len(self.results)),
            "start": str(self.results["datetime"].min()),
            "end": str(self.results["datetime"].max()),
            "total_return": strategy_total,
            "buy_hold_return": buy_hold,
            "excess_return": strategy_total - buy_hold,
            "max_drawdown": float(dd.min()),
            "buy_hold_max_drawdown": float(bench_dd.min()),
            "num_trades": trades,
            "avg_weight": float(self.results["weight"].mean()),
            "risk_off_ratio": float((self.results["target_weight"] < 1.0).mean()),
            "profile": self.profile,
            "min_trade_interval": int(self.min_trade_interval),
        }
        self.metrics.update(self._diagnose())

    def _diagnose(self) -> dict:
        """分解超额收益来自信号质量、降仓效果还是成本。"""
        r = self.results.copy()
        if r.empty:
            return {}

        r["next_bar_return"] = r["bar_return"].shift(-1)
        r["next3_return"] = (
            (1 + r["bar_return"].shift(-1).fillna(0)) *
            (1 + r["bar_return"].shift(-2).fillna(0)) *
            (1 + r["bar_return"].shift(-3).fillna(0)) - 1
        )
        reduced = r["weight"] < 0.999
        reduced_rows = r[reduced]
        full_rows = r[~reduced]

        avoided_downside = float(((1 - reduced_rows["weight"]) *
                                  (-reduced_rows["bar_return"]).clip(lower=0)).sum())
        missed_upside = float(((1 - reduced_rows["weight"]) *
                               reduced_rows["bar_return"].clip(lower=0)).sum())
        total_cost = float(r["cost"].sum())

        weak_signals = r[r["signal"].isin(["SELL", "STRONG SELL"])]
        strong_signals = r[r["signal"].isin(["BUY", "STRONG BUY"])]
        return {
            "reduced_bars": int(reduced.sum()),
            "full_bars": int((~reduced).sum()),
            "reduced_bar_return_mean": float(reduced_rows["bar_return"].mean()) if len(reduced_rows) else 0.0,
            "full_bar_return_mean": float(full_rows["bar_return"].mean()) if len(full_rows) else 0.0,
            "avoided_downside": avoided_downside,
            "missed_upside": missed_upside,
            "total_cost": total_cost,
            "net_risk_control_contribution": avoided_downside - missed_upside - total_cost,
            "weak_signal_next_return": float(weak_signals["next_bar_return"].mean()) if len(weak_signals) else 0.0,
            "weak_signal_next3_return": float(weak_signals["next3_return"].mean()) if len(weak_signals) else 0.0,
            "strong_signal_next_return": float(strong_signals["next_bar_return"].mean()) if len(strong_signals) else 0.0,
            "strong_signal_next3_return": float(strong_signals["next3_return"].mean()) if len(strong_signals) else 0.0,
            "weak_signal_count": int(len(weak_signals)),
            "strong_signal_count": int(len(strong_signals)),
        }

    def report(self) -> str:
        m = self.metrics
        return "\n".join([
            f"分时风险控制回测: {m.get('code')}",
            f"区间: {m.get('start')} ~ {m.get('end')}",
            f"策略收益: {m.get('total_return', 0):+.2%}",
            f"买入持有: {m.get('buy_hold_return', 0):+.2%}",
            f"超额收益: {m.get('excess_return', 0):+.2%}",
            f"最大回撤: {m.get('max_drawdown', 0):.2%}",
            f"持有回撤: {m.get('buy_hold_max_drawdown', 0):.2%}",
            f"交易次数: {m.get('num_trades', 0)}",
            f"平均仓位: {m.get('avg_weight', 0):.1%}",
            f"模式: {m.get('profile', '-')}",
            f"降仓贡献: {m.get('net_risk_control_contribution', 0):+.2%}",
            f"避开下跌: {m.get('avoided_downside', 0):+.2%}",
            f"错过上涨: {m.get('missed_upside', 0):+.2%}",
            f"弱信号后1根: {m.get('weak_signal_next_return', 0):+.3%}",
            f"强信号后1根: {m.get('strong_signal_next_return', 0):+.3%}",
        ])


if __name__ == "__main__":
    code = sys.argv[1] if len(sys.argv) > 1 else "603308"
    days = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    bt = IntradayRiskBacktest(code, lookback_days=days)
    bt.run()
    print(bt.report())
