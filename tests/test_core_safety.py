import unittest
import tempfile

import numpy as np
import pandas as pd

from src.backtester import Backtester
from src.ensemble_ranker import EnsembleRankerEvaluator
from src.feature_engine import FeatureEngine
from src.intraday_backtest import IntradayRiskBacktest
from src.meta_label import T0MetaLabeler
from src.ml_model import MLModel
from src.order_flow import attach_order_flow_features, calc_order_flow_from_ticks
from src.rule_threshold_optimizer import RuleThresholdOptimizer, ThresholdSearchConfig
from src.stock_mixer import StockMixerLiteNet, StockPanelBuilder, torch
from src.t0_predictor import T0Predictor


class CoreSafetyTests(unittest.TestCase):
    def test_missing_fill_does_not_bfill_future_values(self):
        df = pd.DataFrame({
            "date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "code": ["000001", "000001"],
            "close": [10.0, 11.0],
            "factor": [np.nan, 5.0],
        })
        out = FeatureEngine(drop_threshold=1.0).handle_missing(df)
        self.assertEqual(out.loc[0, "factor"], 0.0)
        self.assertEqual(out.loc[1, "factor"], 5.0)

    def test_labels_drop_tail_without_touching_future_target_columns(self):
        dates = pd.date_range("2026-01-01", periods=6)
        rows = []
        for code in ["000001", "000002"]:
            for i, date in enumerate(dates):
                rows.append({"date": date, "code": code, "close": 10 + i, "factor": i})
        df = pd.DataFrame(rows)
        out = FeatureEngine(forward_period=2).generate_labels(df)
        self.assertLess(out["date"].max(), dates.max())
        self.assertTrue(out["label"].notna().all())

    def test_top20_label_drops_future_tail(self):
        dates = pd.date_range("2026-01-01", periods=8)
        rows = []
        for code in ["000001", "000002", "000003", "000004", "000005"]:
            for i, date in enumerate(dates):
                rows.append({"date": date, "code": code, "close": 10 + i + int(code[-1])})
        df = pd.DataFrame(rows)
        out = FeatureEngine(forward_period=3, label_type="top20").generate_labels(df)
        self.assertLessEqual(out["date"].max(), dates[-4])
        self.assertTrue(set(out["label"].unique()).issubset({0.0, 1.0}))

    def test_candidate_pool_keeps_binary_semantics_after_standardize(self):
        df = pd.DataFrame({
            "date": pd.to_datetime(["2026-01-01"] * 4),
            "code": ["000001", "000002", "600000", "300001"],
            "close": [10.0, 11.0, 12.0, 13.0],
            "factor": [1.0, 2.0, 3.0, 4.0],
            "candidate_pool": [1.0, 1.0, 0.0, 0.0],
        })
        out = FeatureEngine().standardize(df)
        self.assertEqual(out["candidate_pool"].tolist(), [1.0, 1.0, 0.0, 0.0])

    def test_model_schema_validation_rejects_extra_features(self):
        ml = MLModel(verbose=False)
        ml.feature_names = ["a", "b"]
        with self.assertRaises(ValueError):
            ml._get_X(pd.DataFrame({"a": [1.0], "b": [2.0], "c": [3.0]}))

    def test_backtester_uses_delayed_execution(self):
        dates = pd.date_range("2026-01-01", periods=4)
        df = pd.DataFrame({
            "date": list(dates) * 2,
            "code": ["000001"] * 4 + ["000002"] * 4,
            "close": [100, 110, 121, 133.1, 100, 100, 100, 100],
            "prediction": [1, 1, 1, 1, 0, 0, 0, 0],
        })
        bt = Backtester(top_k=1, commission=0.0, slippage=0.0,
                        stamp_duty=0.0, limit_threshold=1.0)
        bt.run(df)
        returns = bt.daily_return.tolist()
        self.assertEqual(returns[0], 0.0)
        self.assertEqual(returns[1], 0.0)
        self.assertAlmostEqual(returns[2], 0.10, places=6)

    def test_topk_event_metrics(self):
        dates = pd.date_range("2026-01-01", periods=6)
        rows = []
        for code, pred in [("000001", 2.0), ("000002", 1.0), ("000003", 0.0)]:
            for i, date in enumerate(dates):
                rows.append({
                    "date": date,
                    "code": code,
                    "close": 10 + i * (0.2 if code == "000001" else 0.0),
                    "prediction": pred,
                })
        metrics = Backtester.evaluate_topk_events(pd.DataFrame(rows), top_ks=(1,), horizons=(1, 3))
        self.assertEqual(set(metrics["horizon"]), {1, 3})
        self.assertTrue((metrics["precision_at_k"] >= 0).all())

    def test_t0_meta_label_take_profit_before_stop(self):
        events = pd.DataFrame({
            "code": ["000001"],
            "datetime": [pd.Timestamp("2026-01-01 10:00")],
            "entry_price": [10.0],
        })
        bars = pd.DataFrame({
            "code": ["000001", "000001"],
            "datetime": pd.to_datetime(["2026-01-01 10:05", "2026-01-01 10:10"]),
            "high": [10.15, 10.20],
            "low": [10.01, 10.05],
            "close": [10.12, 10.18],
        })
        out = T0MetaLabeler(take_profit=0.01, stop_loss=-0.01).label(events, bars)
        self.assertEqual(out.loc[0, "meta_label"], 1)

    def test_order_flow_tick_count_diff(self):
        ticks = pd.DataFrame({
            "成交金额": [100.0, 200.0, 1000.0, 300.0],
            "性质": ["买盘", "卖盘", "卖盘", "中性盘"],
        })
        flow = calc_order_flow_from_ticks(ticks, large_amount=500)
        self.assertTrue(flow["available"])
        self.assertEqual(flow["tick_count_diff"], 1)
        self.assertEqual(flow["large_count_diff"], -1)
        self.assertLess(flow["active_amount_diff"], 0)

    def test_order_flow_live_features_attach_to_recent_rows(self):
        bars = pd.DataFrame({
            "datetime": pd.date_range("2026-01-01 09:30", periods=5, freq="5min"),
            "close": [10, 10.1, 10.2, 10.3, 10.4],
        })
        flow = {
            "available": True,
            "tick_count_diff_ratio": 0.2,
            "active_amount_diff_ratio": 0.1,
            "large_amount_diff_ratio": -0.1,
            "buy_count": 10,
            "sell_count": 12,
            "large_count_diff": -1,
        }
        out = attach_order_flow_features(bars, "000001", latest_flow=flow, live_fill_lookback=2)
        self.assertEqual(out["of_tick_count_diff_ratio"].iloc[-1], 0.2)
        self.assertEqual(out["of_tick_count_diff_ratio"].iloc[-3], 0.0)

    def test_intraday_target_weight_risk_control(self):
        bt = IntradayRiskBacktest("000001", profile="balanced")
        self.assertEqual(bt._target_weight("STRONG SELL", -0.5, False, 1.0), 0.0)
        self.assertEqual(bt._target_weight("SELL", -0.2, False, 1.0), bt.reduce_weight)
        self.assertEqual(bt._target_weight("BUY", 0.2, True, 1.0), bt.reduce_weight)
        conservative = IntradayRiskBacktest("000001", profile="conservative")
        self.assertEqual(conservative._target_weight("STRONG SELL", -0.5, False, 1.0), conservative.reduce_weight)
        self.assertEqual(conservative._target_weight("SELL", -0.2, False, 1.0), 1.0)

    def test_t0_schema_contains_monitor_fields(self):
        t0 = T0Predictor("000001")
        t0.df = pd.DataFrame({
            "datetime": pd.date_range("2026-01-01 09:30", periods=80, freq="5min"),
            "open": np.linspace(10, 11, 80),
            "high": np.linspace(10.1, 11.1, 80),
            "low": np.linspace(9.9, 10.9, 80),
            "close": np.linspace(10, 11, 80),
            "volume": np.full(80, 1000),
        })
        t0._build_multiframe()
        result = t0.predict()
        for key in ["vol_ratio", "day_pos", "streak_up", "streak_down", "intraday_pos"]:
            self.assertIn(key, result)

    def test_t0_stock_threshold_override_changes_rule_trigger(self):
        row = pd.Series({
            "close": 10.0,
            "rsi": 26.0,
            "macd_diff": 0.1,
            "ema12": 9.8,
            "ema26": 9.6,
            "vol_ratio": 1.0,
            "vwap_bias": 0.0,
            "day_pos": 0.5,
            "streak_up": 0,
            "streak_down": 0,
            "roc_5": 0.0,
        })
        prev = row.copy()
        base = T0Predictor("000001", load_stock_thresholds=False).score(row, prev)
        tuned = T0Predictor(
            "000001",
            threshold_overrides={"rsi_low": 28, "rsi_high": 78},
            load_stock_thresholds=False,
        ).score(row, prev)
        self.assertIn("RSI偏卖(<30)", base)
        self.assertIn("RSI超卖(<28)", tuned)

    def test_rule_threshold_optimizer_simulate_smoke(self):
        dates = pd.date_range("2026-01-01 09:30", periods=120, freq="5min")
        df = pd.DataFrame({
            "datetime": dates,
            "open": np.linspace(10, 10.8, 120),
            "high": np.linspace(10.1, 10.9, 120),
            "low": np.linspace(9.9, 10.7, 120),
            "close": np.linspace(10, 10.8, 120),
            "volume": np.full(120, 1000),
        })
        t0 = T0Predictor("000001", load_stock_thresholds=False)
        t0.df = df
        t0._build_multiframe()
        t0.compute_all()
        opt = RuleThresholdOptimizer("000001", ThresholdSearchConfig(n_trials=3))
        metrics = opt._simulate(t0.df, {
            "rsi_low": 22,
            "rsi_high": 78,
            "volume_spike": 3.0,
            "vwap_bias": 0.035,
            "day_zone": 0.12,
            "streak": 6,
            "buy_threshold": 0.12,
            "sell_threshold": -0.22,
        })
        self.assertIn("excess_return", metrics)

    @unittest.skipIf(torch is None, "torch not installed")
    def test_stock_mixer_panel_forward_shape(self):
        dates = pd.date_range("2026-01-01", periods=8)
        rows = []
        for code_i in range(4):
            code = f"00000{code_i + 1}"
            for i, date in enumerate(dates):
                rows.append({
                    "date": date,
                    "code": code,
                    "label": float((code_i + i) % 2 == 0),
                    "future_return": 0.01 * (code_i - 1),
                    "factor_a": float(i),
                    "factor_b": float(code_i),
                })
        builder = StockPanelBuilder(lookback=4, min_stocks_per_date=2).fit(pd.DataFrame(rows))
        ds = builder.dataset(builder.dates(), max_stocks_per_date=4, shuffle_stocks=False)
        _, _, x, y, _ = next(ds.iter_days())
        model = StockMixerLiteNet(n_features=x.shape[-1], lookback=4, hidden_size=16,
                                  patch_sizes=(1, 2), market_tokens=2, dropout=0.0)
        out = model(x)
        self.assertEqual(out.shape, y.shape)

    @unittest.skipIf(torch is None, "torch not installed")
    def test_ensemble_ranker_smoke(self):
        dates = pd.date_range("2026-01-01", periods=12)
        rows = []
        for code_i in range(8):
            code = f"00000{code_i + 1}"
            for i, date in enumerate(dates):
                ret = 0.01 * (((i + code_i) % 5) - 2)
                rows.append({
                    "date": date,
                    "code": code,
                    "label": float(ret > 0.0),
                    "future_return": ret,
                    "factor_a": float(i),
                    "factor_b": float(code_i),
                    "factor_c": float((i * code_i) % 7),
                })
        evaluator = EnsembleRankerEvaluator(
            n_splits=2,
            xgb_estimators=2,
            sm_epochs=1,
            sm_lookback=4,
            sm_hidden_size=16,
            sm_market_tokens=2,
            sm_max_stocks_per_date=8,
            min_stocks_per_date=4,
        )
        with tempfile.TemporaryDirectory() as td:
            result = evaluator.run(pd.DataFrame(rows), save_path=f"{td}/ensemble_smoke.json")
        self.assertIn("ensemble", result["metrics"])


if __name__ == "__main__":
    unittest.main()
