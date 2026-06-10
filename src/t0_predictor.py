# -*- coding: utf-8 -*-
"""
T+0 日内预测器 v2
=================
- 60 天 5 分钟 K 线数据 + 多周期交叉特征 (5/15/30 min)
- 启发式规则 + 神经网络加权融合（NN 权重默认 30%）
- 自适应阈值：根据近期触发准确率动态调整

用法:
  t0 = T0Predictor(symbol="600105")
  result = t0.predict()  # 自动融合规则+神经网络
"""

import os
import sys
import time
import json
import logging
import numpy as np
import pandas as pd
from collections import OrderedDict, deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("NO_PROXY", "*")
os.environ.setdefault("no_proxy", "*")

logging.basicConfig(level=logging.WARNING)
log = logging.getLogger("t0")


# ================================================================
# 自适应阈值管理器
# ================================================================
class AdaptiveThresholds:
    """
    每个指标的阈值根据近期触发后的实际结果自动调整。
    维护一个滑动窗口（最近 N 次触发），统计准确率，调整阈值。
    准确率低 → 收紧阈值（更难触发），准确率高 → 放宽阈值。
    """

    def __init__(self):
        # 默认阈值: {name: (low, high, adjust_step)}
        self.defaults = OrderedDict({
            "rsi_low":      22,
            "rsi_high":     78,
            "macd_golden":  0,     # MACD diff > 0 & prev <= 0
            "macd_dead":    0,
            "volume_spike": 3.0,   # 量比阈值
            "vwap_bias":    0.035,  # 3.5%
            "streak":       6,      # 连涨连跌根数
            "day_zone":     0.12,   # 日内高低区域
        })
        self.current = dict(self.defaults)
        self.history = {k: deque(maxlen=30) for k in self.defaults}
        # 历史记录: 每次触发后记录 (规则名, 是否正确, 触发时间)

    def record(self, rule_name: str, was_correct: bool):
        """记录一次触发的准确率反馈。"""
        if rule_name in self.history:
            self.history[rule_name].append(was_correct)
            self._adjust(rule_name)

    def _adjust(self, rule_name: str):
        """根据近期准确率调整阈值。"""
        hist = self.history[rule_name]
        if len(hist) < 5:
            return  # 样本太少不调整

        accuracy = sum(hist) / len(hist)
        current_val = self.current[rule_name]

        if accuracy < 0.3 and len(hist) >= 8:
            # 准确率低，收紧阈值（更难触发）
            if rule_name in ("rsi_low",):
                self.current[rule_name] = max(10, current_val - 2)
            elif rule_name in ("rsi_high",):
                self.current[rule_name] = min(90, current_val + 2)
            elif rule_name == "volume_spike":
                self.current[rule_name] = min(8.0, current_val + 0.5)
            elif rule_name == "vwap_bias":
                self.current[rule_name] = min(0.08, current_val + 0.005)
            elif rule_name == "streak":
                self.current[rule_name] = min(12, current_val + 1)
        elif accuracy > 0.7 and len(hist) >= 5:
            # 准确率高，放宽阈值（更容易触发）
            if rule_name in ("rsi_low",):
                self.current[rule_name] = min(30, current_val + 2)
            elif rule_name in ("rsi_high",):
                self.current[rule_name] = max(70, current_val - 2)
            elif rule_name == "volume_spike":
                self.current[rule_name] = max(2.0, current_val - 0.3)
            elif rule_name == "vwap_bias":
                self.current[rule_name] = max(0.015, current_val - 0.003)
            elif rule_name == "streak":
                self.current[rule_name] = max(3, current_val - 1)

    def get(self, name: str):
        return self.current.get(name, self.defaults.get(name, 0))

    def summary(self) -> dict:
        """返回当前阈值 vs 默认值的对比。"""
        return {
            k: {"default": self.defaults[k], "current": self.current[k],
                "accuracy": sum(self.history[k]) / len(self.history[k])
                if len(self.history[k]) >= 5 else None}
            for k in self.defaults
        }


# 全局阈值实例
_thresholds = AdaptiveThresholds()


# ================================================================
# T+0 预测器
# ================================================================
class T0Predictor:
    """
    T+0 日内预测器 v2。
    双引擎：启发式规则 + 神经网络加权融合。
    """

    NN_WEIGHT = 0.30

    def __init__(self, symbol: str = None, lookback_days: int = 60, nn_weight: float = None,
                 threshold_overrides: dict = None, load_stock_thresholds: bool = True):
        self.symbol = symbol
        self.lookback_days = lookback_days
        self.threshold_overrides = dict(threshold_overrides or {})
        self._manual_threshold_overrides = bool(threshold_overrides)
        self.load_stock_thresholds = load_stock_thresholds
        if load_stock_thresholds and symbol and not self.threshold_overrides:
            self._load_stock_threshold_overrides(symbol)
        # 从 AutoTuner 读取该股票的个性化权重
        try:
            from src.auto_tuner import get_tuner
            tuner = get_tuner()
            stock_w = tuner.get_stock_nn_weight(symbol) if symbol else None
            self.nn_weight = nn_weight or stock_w or tuner.get_nn_weight()
            self.rule_weights = tuner.params["t0"]["rule_weights"]
            self.tuner = tuner
        except Exception:
            self.nn_weight = nn_weight or self.NN_WEIGHT
            self.rule_weights = {}
            self.tuner = None

        # 数据
        self.df = None         # 5-min
        self.df_15 = None      # 15-min (聚合自 5min)
        self.df_30 = None      # 30-min (聚合自 5min)

        # 神经网络（懒加载）
        self._neural = None
        self._meta = None

    def _load_stock_threshold_overrides(self, symbol: str):
        if self._manual_threshold_overrides or not self.load_stock_thresholds:
            return
        try:
            from src.rule_threshold_optimizer import load_stock_thresholds
            loaded = load_stock_thresholds(symbol)
            self.threshold_overrides = dict(loaded or {})
        except Exception:
            self.threshold_overrides = {}

    def _threshold(self, name: str):
        if name in self.threshold_overrides:
            return self.threshold_overrides[name]
        return _thresholds.get(name)

    # ================================================================
    # 1. 数据获取 (60 天, 5 分钟)
    # ================================================================
    def load_data(self, symbol: str = None) -> pd.DataFrame:
        code = (symbol or self.symbol).strip().zfill(6)
        self.symbol = code
        self._load_stock_threshold_overrides(code)

        print(f"[T0] Loading {code} 5-min data (lookback={self.lookback_days}d)...")

        # 优先使用本地缓存（同一天内增量拉取，避免重复下载 60 天数据）
        try:
            from src.data_cache import fetch_5min
            df = fetch_5min(code, lookback_days=self.lookback_days)
        except Exception as e:
            log.warning("cache fetch failed for %s, fallback to AkShare: %s", code, e)
            # 缓存不可用，退回原始下载
            import akshare as ak
            tx_code = f"sz{code}" if code.startswith(("0", "2", "3")) else f"sh{code}"
            df = ak.stock_zh_a_minute(symbol=tx_code, period="5")
            if df is None or df.empty:
                raise RuntimeError(f"Failed: {code}")
            df = df.rename(columns={"day": "datetime"})
            df["datetime"] = pd.to_datetime(df["datetime"])
            for col in ["open", "high", "low", "close", "volume"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df.sort_values("datetime").reset_index(drop=True)
            cutoff = df["datetime"].dt.date.max() - pd.Timedelta(days=self.lookback_days)
            df = df[df["datetime"].dt.date >= cutoff].copy()

        for col in ["open", "high", "low", "close", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        self.df = df
        print(f"  -> {len(df)} bars, {df['datetime'].min()} ~ {df['datetime'].max()}")

        # 构建多周期数据
        self._build_multiframe()
        return df

    def _build_multiframe(self):
        """从 5min K 线聚合 15min 和 30min K 线。"""
        df = self.df.set_index("datetime")

        def _resample(freq):
            return df.resample(freq).agg({
                "open": "first", "high": "max", "low": "min",
                "close": "last", "volume": "sum",
            }).dropna()

        self.df_15 = _resample("15min").reset_index()
        self.df_30 = _resample("30min").reset_index()

    # ================================================================
    # 2. 技术指标计算 (单周期)
    # ================================================================
    def _compute_indicators(self, df: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
        """对任意周期的 DataFrame 计算技术指标。prefix 如 '15m_' 用于区分。"""
        df = df.copy()
        c, h, l, v = df["close"], df["high"], df["low"], df["volume"]

        # RSI(14)
        delta = c.diff()
        gain = delta.clip(lower=0).ewm(span=14, adjust=False).mean()
        loss = (-delta).clip(lower=0).ewm(span=14, adjust=False).mean()
        rs = gain / loss.replace(0, 1)
        df[f"{prefix}rsi"] = 100 - 100 / (1 + rs)

        # MACD
        e12 = c.ewm(span=12, adjust=False).mean()
        e26 = c.ewm(span=26, adjust=False).mean()
        df[f"{prefix}macd"] = e12 - e26
        df[f"{prefix}macd_signal"] = df[f"{prefix}macd"].ewm(span=9, adjust=False).mean()
        df[f"{prefix}macd_diff"] = df[f"{prefix}macd"] - df[f"{prefix}macd_signal"]

        # EMA
        df[f"{prefix}ema12"] = e12
        df[f"{prefix}ema26"] = e26

        # 量比
        vm20 = v.rolling(20).mean()
        df[f"{prefix}vol_ratio"] = v / vm20.replace(0, np.nan)

        # VWAP 日内
        cpv = (c * v).expanding().sum()
        cv = v.expanding().sum()
        df[f"{prefix}vwap"] = cpv / cv.replace(0, 1)
        df[f"{prefix}vwap_bias"] = (c - df[f"{prefix}vwap"]) / df[f"{prefix}vwap"]

        # 日内位置
        dh = df.groupby(df["datetime"].dt.date)["high"].cummax()
        dl = df.groupby(df["datetime"].dt.date)["low"].cummin()
        df[f"{prefix}day_pos"] = (c - dl) / (dh - dl).replace(0, 1)

        # 连涨连跌
        is_up = (c > c.shift(1)).astype(int)
        df[f"{prefix}streak_up"] = is_up * (is_up.groupby((is_up != is_up.shift(1)).cumsum()).cumcount() + 1)
        df[f"{prefix}streak_down"] = (1 - is_up) * ((1 - is_up).groupby(((1 - is_up) != (1 - is_up).shift(1)).cumsum()).cumcount() + 1)

        # 变化率
        for n in [5, 10, 20]:
            df[f"{prefix}roc_{n}"] = c.pct_change(n)

        return df

    def compute_all(self):
        """计算 5min + 15min + 30min 所有指标 + 跨周期交叉特征。"""
        self.df = self._compute_indicators(self.df, "")

        # 多周期数据量可能不够，仅计算可用的
        if self.df_15 is not None and len(self.df_15) > 30:
            self.df_15 = self._compute_indicators(self.df_15, "15m_")
        if self.df_30 is not None and len(self.df_30) > 15:
            self.df_30 = self._compute_indicators(self.df_30, "30m_")

        self._add_cross_features()

    def _add_cross_features(self):
        """跨周期交叉特征：周期之间的背离和共振。"""
        df = self.df
        if df is None or len(df) < 30:
            return

        def _align_prev(source_df, col, target_idx):
            """从 source_df 中找到 target_idx 对应时间之前最近的值。"""
            if source_df is None or len(source_df) < 2 or col not in source_df.columns:
                return np.nan
            t = df.iloc[target_idx]["datetime"]
            prev = source_df[source_df["datetime"] <= t]
            return prev.iloc[-1][col] if len(prev) > 0 else np.nan

        cross_feats = []
        for i in range(len(df)):
            feats = {}

            # 5min RSI vs 15min RSI 背离
            if self.df_15 is not None:
                rsi15 = _align_prev(self.df_15, "15m_rsi", i)
                if not np.isnan(rsi15):
                    feats["rsi_divergence"] = df.iloc[i].get("rsi", 50) - rsi15

            # 5min MACD diff vs 15min MACD diff
            if self.df_15 is not None:
                macd15 = _align_prev(self.df_15, "15m_macd_diff", i)
                if not np.isnan(macd15):
                    feats["macd_resonance"] = (df.iloc[i].get("macd_diff", 0) > 0) == (macd15 > 0)

            # 5min vs 30min EMA 乖离
            if self.df_30 is not None:
                ema30 = _align_prev(self.df_30, "30m_ema26", i)
                c = df.iloc[i]["close"]
                if not np.isnan(ema30) and ema30 > 0:
                    feats["ema30_bias"] = (c - ema30) / ema30

            # 5min 当前价 vs 15min 和 30min 的高低点
            if self.df_15 is not None:
                h15 = _align_prev(self.df_15, "high", i)
                l15 = _align_prev(self.df_15, "low", i)
                if not (np.isnan(h15) or np.isnan(l15)) and h15 > l15:
                    c = df.iloc[i]["close"]
                    feats["pos_in_15m"] = (c - l15) / (h15 - l15)

            cross_feats.append(feats)

        # 将交叉特征合并到主 DataFrame
        for k in cross_feats[0].keys() if cross_feats else []:
            self.df[k] = [f.get(k, np.nan) for f in cross_feats]
            self.df[k] = self.df[k].ffill().fillna(0)

    # ================================================================
    # 3. 评分引擎（自适应阈值版）
    # ================================================================
    def score(self, row: pd.Series, prev: pd.Series = None) -> OrderedDict:
        scores = OrderedDict()

        # --- RSI ---
        rsi = row.get("rsi", 50)
        rsi_low = self._threshold("rsi_low")
        rsi_high = self._threshold("rsi_high")
        if rsi < rsi_low:
            scores[f"RSI超卖(<{rsi_low})"] = 2.0
        elif rsi < rsi_low + 8:
            scores[f"RSI偏卖(<{rsi_low+8})"] = 1.0
        elif rsi > rsi_high:
            scores[f"RSI超买(>{rsi_high})"] = -2.0
        elif rsi > rsi_high - 8:
            scores[f"RSI偏买(>{rsi_high-8})"] = -1.0
        else:
            scores["RSI中性"] = 0.0

        # --- MACD 交叉 ---
        macd_diff = row.get("macd_diff", 0)
        prev_diff = prev.get("macd_diff", 0) if prev is not None else 0
        if macd_diff > 0 and prev_diff <= 0:
            scores["MACD金叉"] = 1.5
        elif macd_diff < 0 and prev_diff >= 0:
            scores["MACD死叉"] = -1.5
        elif macd_diff > 0:
            scores["MACD多头"] = 0.5
        else:
            scores["MACD空头"] = -0.5

        # --- EMA 排列 ---
        c = row["close"]
        e12 = row.get("ema12", c)
        e26 = row.get("ema26", c)
        if c > e12 > e26:
            scores["EMA多头排列"] = 1.0
        elif c < e12 < e26:
            scores["EMA空头排列"] = -1.0
        elif c > e12:
            scores["EMA短多"] = 0.5
        else:
            scores["EMA短空"] = -0.5

        # --- 量比 ---
        vr = row.get("vol_ratio", 1)
        v_spike = self._threshold("volume_spike")
        if vr > v_spike and c > e12:
            scores[f"放量上攻(>{v_spike}x)"] = 1.5
        elif vr > v_spike and c < e12:
            scores[f"放量下杀(>{v_spike}x)"] = -1.5
        elif vr < 0.5:
            scores["缩量观望"] = 0.0
        elif vr > 1.3:
            scores["量能活跃"] = 0.5

        # --- VWAP ---
        bias = row.get("vwap_bias", 0)
        vwap_thr = self._threshold("vwap_bias")
        if bias > vwap_thr:
            scores[f"VWAP高位(>{vwap_thr:.1%})"] = -1.0
        elif bias < -vwap_thr:
            scores[f"VWAP低位(<{-vwap_thr:.1%})"] = 1.0
        elif bias > vwap_thr / 2:
            scores["VWAP偏上"] = -0.3
        elif bias < -vwap_thr / 2:
            scores["VWAP偏下"] = 0.3

        # --- 日内位置 ---
        ipos = row.get("day_pos", 0.5)
        zone = self._threshold("day_zone")
        if ipos < zone:
            scores[f"日内低位(<{zone:.0%})"] = 1.0
        elif ipos > 1 - zone:
            scores[f"日内高位(>{1-zone:.0%})"] = -1.0

        # --- 连续涨跌 ---
        cup = row.get("streak_up", 0)
        cdown = row.get("streak_down", 0)
        s_thr = int(self._threshold("streak"))
        if cup >= s_thr:
            scores[f"连涨超买(>={s_thr})"] = -1.0
        elif cdown >= s_thr:
            scores[f"连跌超卖(>={s_thr})"] = 1.0

        # --- 短期动量 ---
        roc5 = row.get("roc_5", 0)
        if roc5 > 0.02:
            scores["短期急涨"] = -0.5
        elif roc5 < -0.02:
            scores["短期急跌"] = 0.5

        # --- 跨周期交叉特征 ---
        divergence = row.get("rsi_divergence", 0)
        if abs(divergence) > 15:
            if divergence > 0:
                scores["5min强于15min"] = 0.5
            else:
                scores["5min弱于15min"] = -0.5

        resonance = row.get("macd_resonance", 0)
        if resonance:
            scores["MACD多周期共振"] = 1.0 if row.get("macd_diff", 0) > 0 else -1.0

        pos15 = row.get("pos_in_15m", 0.5)
        if not np.isnan(pos15):
            if pos15 < 0.1:
                scores["15min低位"] = 0.5
            elif pos15 > 0.9:
                scores["15min高位"] = -0.5

        ema30b = row.get("ema30_bias", 0)
        if not np.isnan(ema30b):
            if ema30b > 0.03:
                scores["30min乖离高位"] = -0.5
            elif ema30b < -0.03:
                scores["30min乖离低位"] = 0.5

        return scores

    def _compute_total(self, scores: OrderedDict) -> tuple:
        # 应用 AutoTuner 权重
        weighted = 0
        for k, v in scores.items():
            for rule_key in self.rule_weights:
                if rule_key in k.lower():
                    v = v * self.rule_weights[rule_key]
                    break
            weighted += v
        total = weighted if self.rule_weights else sum(scores.values())
        norm = np.clip(total / 8.0, -1, 1)

        strong_buy = float(self.threshold_overrides.get("strong_buy_threshold", 0.35))
        buy = float(self.threshold_overrides.get("buy_threshold", 0.12))
        strong_sell = float(self.threshold_overrides.get("strong_sell_threshold", -0.35))
        sell = float(self.threshold_overrides.get("sell_threshold", -0.12))

        if norm > strong_buy:
            sig, direc = "STRONG BUY", "强烈看多"
        elif norm > buy:
            sig, direc = "BUY", "偏多"
        elif norm < strong_sell:
            sig, direc = "STRONG SELL", "强烈看空"
        elif norm < sell:
            sig, direc = "SELL", "偏空"
        else:
            sig, direc = "HOLD", "震荡中性"

        return sig, direc, total, norm

    # ================================================================
    # 4. 神经网络
    # ================================================================
    def _get_neural(self):
        if self._neural is None:
            try:
                from src.t0_neural import T0NeuralModel
                m = T0NeuralModel()
                m.load()
                self._neural = m
            except Exception:
                self._neural = False
        return self._neural if self._neural is not False else None

    # ================================================================
    # 5. 主预测
    # ================================================================
    def predict(self, symbol: str = None) -> dict:
        if symbol:
            self.load_data(symbol)
        if self.df is None:
            self.load_data()
        self.compute_all()

        latest = self.df.iloc[-1].copy()
        prev = self.df.iloc[-2].copy() if len(self.df) > 1 else latest

        # 规则评分
        scores = self.score(latest, prev)
        sig, direc, total, norm = self._compute_total(scores)

        # 逐笔成交单数差近似因子。免费接口没有 Level-2 委托单数，
        # 这里用买/卖盘成交笔数和金额做近似。
        order_flow = self._get_order_flow()
        if order_flow.get("available"):
            self._attach_order_flow(order_flow)
            self._apply_order_flow_scores(scores, order_flow)
            sig, direc, total, norm = self._compute_total(scores)

        # 神经网络预测
        nn = self._get_neural()
        nn_result = None
        nn_prob = None

        if nn:
            try:
                nn_result = nn.predict(self)
                if "error" not in nn_result:
                    nn_prob = nn_result.get("prob_up", 0.5)
                    # 神经网络得分偏向: (prob - 0.5) * 2 → [-1, 1]
                    nn_bias = (nn_prob - 0.5) * 2

                    # Meta-Learner 动态权重（根据市场体制调整 NN 占比）
                    dyn_weight = self.nn_weight  # default
                    try:
                        from src.t0_neural import MetaFusion
                        if self._meta is None:
                            self._meta = MetaFusion()
                        dyn_weight = self._meta.get_nn_weight(self)
                    except Exception:
                        pass

                    # 加权融合: 规则得分 * (1-w) + 神经网络 * w
                    combined = norm * (1 - dyn_weight) + nn_bias * dyn_weight
                    if combined > 0.35:
                        sig, direc = "STRONG BUY", "双引擎强烈看多"
                    elif combined > 0.12:
                        sig, direc = "BUY", "双引擎偏多"
                    elif combined < -0.35:
                        sig, direc = "STRONG SELL", "双引擎强烈看空"
                    elif combined < -0.12:
                        sig, direc = "SELL", "双引擎偏空"
                    else:
                        sig, direc = "HOLD", "双引擎中性"
                    scores[f"NN({nn_prob:.0%})w={self.nn_weight}"] = round(nn_bias * self.nn_weight, 2)
                    norm = combined
            except Exception as e:
                log.warning("neural fusion failed for %s: %s", self.symbol, e)

        return {
            "symbol": self.symbol,
            "datetime": str(latest["datetime"]),
            "close": latest["close"],
            "volume": int(latest["volume"]),
            "rsi": round(latest.get("rsi", 50), 1),
            "vol_ratio": float(latest.get("vol_ratio", 1) if not pd.isna(latest.get("vol_ratio", 1)) else 1),
            "day_pos": float(latest.get("day_pos", 0.5) if not pd.isna(latest.get("day_pos", 0.5)) else 0.5),
            "streak_up": int(latest.get("streak_up", 0) if not pd.isna(latest.get("streak_up", 0)) else 0),
            "streak_down": int(latest.get("streak_down", 0) if not pd.isna(latest.get("streak_down", 0)) else 0),
            "vwap_bias": f"{latest.get('vwap_bias', 0):.2%}",
            "intraday_pos": f"{latest.get('day_pos', 0.5):.1%}",
            "signal": sig,
            "direction": direc,
            "score_total": round(total, 2),
            "score_normalized": round(norm, 2),
            "scores_detail": scores,
            "signals": self._recent_signals(10),
            "neural_prob": nn_prob,
            "nn_weight": self.nn_weight,
            "order_flow": order_flow,
            "stock_thresholds": self.threshold_overrides or None,
            "thresholds": _thresholds.summary() if len(scores) > 5 else None,
        }

    def _get_order_flow(self) -> dict:
        if os.getenv("T0_ORDER_FLOW_ENABLED", "1") == "0":
            return {"available": False, "reason": "disabled"}
        try:
            from src.order_flow import fetch_order_flow, save_order_flow_snapshot
            flow = fetch_order_flow(self.symbol)
            if flow.get("available"):
                save_order_flow_snapshot(self.symbol, flow)
            return flow
        except Exception as e:
            log.warning("order flow failed for %s: %s", self.symbol, e)
            return {"available": False, "reason": str(e)[:120]}

    def _attach_order_flow(self, flow: dict):
        try:
            from src.order_flow import attach_order_flow_features
            self.df = attach_order_flow_features(
                self.df,
                self.symbol,
                latest_flow=flow,
                live_fill_lookback=60,
            )
            self._build_multiframe()
        except Exception as e:
            log.warning("attach order flow failed for %s: %s", self.symbol, e)

    @staticmethod
    def _apply_order_flow_scores(scores: OrderedDict, flow: dict):
        count_ratio = float(flow.get("tick_count_diff_ratio", 0))
        amount_ratio = float(flow.get("active_amount_diff_ratio", 0))
        large_ratio = float(flow.get("large_amount_diff_ratio", 0))

        if count_ratio > 0.12:
            scores["近似单数差增仓"] = 0.8
        elif count_ratio < -0.12:
            scores["近似单数差减仓"] = -0.8

        if amount_ratio > 0.15:
            scores["主动买入金额占优"] = 0.6
        elif amount_ratio < -0.15:
            scores["主动卖出金额占优"] = -0.6

        if large_ratio > 0.20:
            scores["大单买入占优"] = 0.5
        elif large_ratio < -0.20:
            scores["大单卖出占优"] = -0.5

    def _recent_signals(self, n=10):
        if self.df is None or len(self.df) < n + 2:
            return []
        recent = self.df.iloc[-n:].copy()
        out = []
        for i in range(len(recent)):
            row = recent.iloc[i].copy()
            prev = recent.iloc[i - 1] if i > 0 else row
            s = self.score(row, prev)
            _, _, _, norm = self._compute_total(s)
            out.append({
                "time": str(row["datetime"]).split(" ")[-1],
                "close": row["close"],
                "score": round(norm, 2),
            })
        return out


# ================================================================
# 打印
# ================================================================
def print_t0_report(result: dict):
    print()
    print("=" * 55)
    print(f"  T+0 Prediction: {result['symbol']}")
    print("=" * 55)
    print(f"  Time     : {result['datetime']}")
    print(f"  Close    : {result['close']:.2f}")
    print(f"  RSI(14)  : {result['rsi']:.1f}")
    print(f"  VWAP     : {result['vwap_bias']}")
    print(f"  Day Pos  : {result['intraday_pos']}")
    flow = result.get("order_flow", {})
    if flow.get("available"):
        print(f"  OrderFlow: 单数差近似 {flow.get('tick_count_diff', 0):+d} "
              f"({flow.get('tick_count_diff_ratio', 0):+.1%}), "
              f"主动金额差 {flow.get('active_amount_diff_ratio', 0):+.1%}, "
              f"大单金额差 {flow.get('large_amount_diff_ratio', 0):+.1%}")
    if result.get("neural_prob"):
        print(f"  NN Prob  : {result['neural_prob']:.1%} (w={result.get('nn_weight', 0.3)})")
    print(f"  Score    : {result['score_total']:+.2f} (norm: {result['score_normalized']:+.2f})")
    print(f"  Signal   : {result['signal']}  ({result['direction']})")
    print(f"\n  Breakdown:")
    for k, v in result["scores_detail"].items():
        sign = "+" if v > 0 else ("-" if v < 0 else " ")
        bar = "|" * abs(int(v * 5))
        print(f"    {sign}{abs(v):.1f}  {k:25s} {bar}")
    print()
    if result.get("signals"):
        print(f"  Recent 10 bars:")
        for s in result["signals"]:
            bar = "[+]" if s["score"] > 0.15 else ("[-]" if s["score"] < -0.15 else "[=]")
            print(f"    {bar} {s['time']}  {s['close']:.2f}  s={s['score']:+.2f}")
    print()


if __name__ == "__main__":
    t0 = T0Predictor()
    r = t0.predict("600105")
    print_t0_report(r)
