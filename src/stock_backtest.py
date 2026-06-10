# -*- coding: utf-8 -*-
"""
个股滚动回测模块
=================
用股票自身历史数据做 Walk-Forward 验证，评估模型在这只股上的真实效果。

方法：
  1. 下载 2 年日线 → 计算 19 个量价因子
  2. 滚动窗口：训练 250 天 → 预测 20 天 → 向前滚动 → 重复
  3. 时序标准化（用自身历史均值和标准差，非截面）
  4. 指标：方向准确率、累计收益、最大回撤、夏普

输出：
  - 回测指标汇总
  - 每日预测 vs 实际对比
  - 策略资金曲线
"""

import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import xgboost as xgb

os.environ.setdefault("NO_PROXY", "*")
os.environ.setdefault("no_proxy", "*")


# ================================================================
# 数据 & 因子
# ================================================================
def download_history(code: str, days: int = 500, start_date: str = None, end_date: str = None) -> pd.DataFrame:
    """下载个股日线数据（复权）。"""
    import akshare as ak
    if end_date:
        end = end_date
    else:
        end = pd.Timestamp.now().strftime("%Y%m%d")
    if start_date:
        start = start_date
    else:
        start = (pd.Timestamp.now() - pd.Timedelta(days=days + 60)).strftime("%Y%m%d")

    tx = f"sz{code}" if code.startswith(("0","2","3")) else f"sh{code}"
    df = ak.stock_zh_a_hist_tx(symbol=tx, start_date=start, end_date=end, adjust="qfq")
    if df is None or df.empty:
        raise RuntimeError(f"Failed: {code}")

    df = df.rename(columns={"date": "date", "open": "open", "close": "close",
                             "high": "high", "low": "low", "amount": "volume"})
    df["date"] = pd.to_datetime(df["date"])
    for col in ["open","high","low","close","volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.sort_values("date").reset_index(drop=True)
    if start_date or end_date:
        return df  # 指定日期时不截断
    return df.tail(days)


def compute_factors(df: pd.DataFrame) -> pd.DataFrame:
    """计算 19 个量价因子 + 标签（时序版本，非截面）。"""
    df = df.copy()
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]

    # MACD
    e12, e26 = c.ewm(12, adjust=False).mean(), c.ewm(26, adjust=False).mean()
    df["macd"] = e12 - e26
    df["macd_signal"] = df["macd"].ewm(9, adjust=False).mean()
    df["macd_diff"] = df["macd"] - df["macd_signal"]

    # RSI
    d = c.diff()
    g, l_ = d.clip(0), (-d).clip(0)
    rs = g.ewm(14, adjust=False).mean() / l_.ewm(14, adjust=False).mean().replace(0, 1)
    df["rsi"] = 100 - 100 / (1 + rs)

    # EMA
    df["ema12"], df["ema26"], df["ema50"] = (
        c.ewm(12, adjust=False).mean(), c.ewm(26, adjust=False).mean(), c.ewm(50, adjust=False).mean())
    df["ema12_bias"] = (c - df["ema12"]) / df["ema12"]
    df["ema26_bias"] = (c - df["ema26"]) / df["ema26"]
    df["ema50_bias"] = (c - df["ema50"]) / df["ema50"]

    # 价格因子
    df["pct_change"] = c.pct_change()
    df["change"] = c.diff()
    df["amplitude"] = (h - l) / l
    df["open"] = df["open"] / c.shift(1) - 1  # open gap
    df["high"] = h / c.shift(1) - 1
    df["low"] = l / c.shift(1) - 1

    # 量
    df["volume_ma5"] = v.rolling(5).mean()
    df["volume_ratio"] = v / df["volume_ma5"].replace(0, np.nan)
    df["volume"] = v / v.shift(1)

    # 标签: 未来 5 日收益（信号稳定，噪音低）
    df["future_ret"] = c.shift(-5) / c - 1
    df["label"] = df["future_ret"]
    df["label_clf"] = (df["future_ret"] > 0).astype(int)

    # 新闻情绪因子（尝试加载）
    try:
        from src.sentiment import compute_daily_sentiment
        sentiment = compute_daily_sentiment(code=None, name=None)
        # 传 code 参数进去
    except Exception:
        sentiment = None

    return df


def add_sentiment(df: pd.DataFrame, code: str) -> pd.DataFrame:
    """把新闻情绪因子合并到 DataFrame。"""
    try:
        from src.sentiment import compute_daily_sentiment
        sent = compute_daily_sentiment(code)
        if sent.empty:
            return df
        df["date_only"] = df["date"].dt.date
        sent_df = sent.reset_index()
        sent_df.columns = ["date_only", "sentiment"]
        sent_df["date_only"] = pd.to_datetime(sent_df["date_only"]).dt.date
        df["date_only"] = df["date"].dt.date
        df = df.merge(sent_df, on="date_only", how="left")
        df["sentiment"] = df["sentiment"].fillna(0)
        # 情绪变化
        df["sentiment_change"] = df["sentiment"].diff().fillna(0)
        df = df.drop(columns=["date_only"])
        print(f"  [情绪] 合并完成, {df['sentiment'].abs().sum():.0f} 条非零情绪")
        return df
    except Exception as e:
        print(f"  [情绪] 加载失败: {e}")
        df["sentiment"] = 0.0
        df["sentiment_change"] = 0.0
        return df


def rolling_standardize(df: pd.DataFrame, feature_cols: list, window: int = 60) -> pd.DataFrame:
    """时序滚动标准化：用过去 window 天的均值和标准差做 Z-score。"""
    df = df.copy()
    for col in feature_cols:
        mu = df[col].rolling(window, min_periods=20).mean()
        sg = df[col].rolling(window, min_periods=20).std().replace(0, 1)
        df[col] = (df[col] - mu) / sg
    return df


# ================================================================
# Walk-Forward 回测
# ================================================================
class StockWalkForward:
    """
    个股滚动回测。
    train_window: 训练天数
    test_window:  每次预测天数
    """

    def __init__(self, code: str, train_window: int = 500, test_window: int = 20,
                 start_date: str = None, end_date: str = None,
                 commission: float = 0.0003, slippage: float = 0.0001,
                 stamp_duty: float = 0.0005,
                 strategy_mode: str = "risk_control"):
        self.code = code
        self.train_window = train_window
        self.test_window = test_window
        self.start_date = start_date
        self.end_date = end_date
        self.commission = commission
        self.slippage = slippage
        self.stamp_duty = stamp_duty
        self.strategy_mode = strategy_mode
        self.results = None
        self.metrics = {}

    def run(self) -> dict:
        print(f"[回测] {self.code} (train={self.train_window}d, test={self.test_window}d)")

        # 1. 数据
        raw = download_history(self.code, days=600,
                               start_date=self.start_date, end_date=self.end_date)
        df = compute_factors(raw)
        df = add_sentiment(df, self.code)

        feat_cols = [c for c in df.columns if c not in
                     ("date","close","label","label_clf","future_ret",
                      "ema12","ema26","ema50",
                      "open_raw", "high_raw", "low_raw")]
        print(f"  [数据] 原始={len(df)}", end="")
        df = df.dropna(subset=feat_cols + ["label"]).reset_index(drop=True)
        print(f" → 去NA={len(df)}", end="")
        df = rolling_standardize(df, feat_cols, window=60)
        df = df.dropna(subset=feat_cols).reset_index(drop=True)
        print(f" → 标准化后={len(df)}")

        # 自适应训练窗口：最多用 70% 数据训练，保证有足够测试期
        available = len(df)
        max_train = max(120, int(available * 0.7))
        if self.train_window > max_train:
            self.train_window = max_train
        total_needed = self.train_window + self.test_window
        if available < total_needed:
            self.train_window = max(120, available - self.test_window - 10)
            if available < 140:
                raise RuntimeError(f"数据不足: {available} 天, 至少需要 140")
        print(f"  [自适应] 训练窗口={self.train_window}d, 可用={available}d")

        # 2. Walk-forward
        all_preds, all_actuals, all_dates = [], [], []
        equity = [1.0]
        positions = []
        daily_benchmark = []  # 每日实际 1 日收益率
        current_weight = 0.0
        pending_weight = 0.0

        i = self.train_window
        while i + self.test_window <= len(df):
            train = df.iloc[i - self.train_window : i]
            test = df.iloc[i : i + self.test_window]

            X_tr = train[feat_cols].values
            y_tr = train["label"].values
            X_te = test[feat_cols].values

            # 训练
            model = xgb.XGBRegressor(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.7,
                reg_alpha=0.1, reg_lambda=0.5, random_state=42, n_jobs=-1,
            )
            model.fit(X_tr, y_tr, verbose=False)
            preds = model.predict(X_te)

            # 风险控制模式：默认持有，只有模型预测明显弱于训练期常态才降仓。
            # 这更适合监控股；旧版 long_cash 是预测>0 才持有。
            risk_off_threshold = np.quantile(y_tr, 0.30)

            # 记录
            for j in range(len(preds)):
                all_preds.append(preds[j])
                all_actuals.append(test["label"].iloc[j])
                all_dates.append(test["date"].iloc[j])

                score = preds[j]
                if self.strategy_mode == "long_cash":
                    signal_weight = 1.0 if score > 0 else 0.0
                elif self.strategy_mode == "risk_control":
                    signal_weight = 0.0 if score < risk_off_threshold else 1.0
                else:
                    raise ValueError(f"未知策略模式: {self.strategy_mode}")

                # 上一交易日生成的信号在当前交易日执行，避免同日预测同日成交。
                target_weight = pending_weight
                buy_turnover = max(target_weight - current_weight, 0.0)
                sell_turnover = max(current_weight - target_weight, 0.0)
                trade_cost = ((buy_turnover + sell_turnover) *
                              (self.commission + self.slippage) +
                              sell_turnover * self.stamp_duty)
                current_weight = target_weight
                one_day_ret = (test["close"].iloc[j+1] / test["close"].iloc[j] - 1) \
                    if j + 1 < len(test) else 0
                ret = one_day_ret * current_weight - trade_cost
                equity.append(equity[-1] * (1 + ret))
                positions.append(current_weight)
                daily_benchmark.append(one_day_ret)  # 买入持有的每日收益
                pending_weight = signal_weight

            i += self.test_window

        self.results = pd.DataFrame({
            "date": all_dates,
            "predicted": all_preds,
            "actual": all_actuals,
        })

        self.equity = pd.Series(equity, name="equity")
        self.positions = positions
        self.daily_benchmark = daily_benchmark
        # 全区间买入持有（未标准化的原始数据）
        all_rets = raw["close"].pct_change().dropna().values
        self.full_buy_hold = np.prod(1 + all_rets) - 1 if len(all_rets) > 0 else 0
        self._compute_metrics()
        return self.metrics

    def _compute_metrics(self):
        r = self.results
        n = len(r)
        wins = ((r["predicted"] > 0) & (r["actual"] > 0)).sum() + ((r["predicted"] <= 0) & (r["actual"] <= 0)).sum()
        direction_acc = wins / n if n > 0 else 0

        # IC
        ic, _ = spearmanr(r["predicted"], r["actual"]) if n > 5 else (0, 0)

        # 策略收益
        eq = self.equity
        total_ret = eq.iloc[-1] - 1
        n_years = n / 252
        cagr = (1 + total_ret) ** (1 / n_years) - 1 if n_years > 0 else 0

        dd = (eq - eq.expanding().max()) / eq.expanding().max()
        max_dd = dd.min()

        # 交易统计
        pos_series = pd.Series(self.positions)
        trades = (pos_series.diff().abs() > 0).sum()  # 仓位变化次数 = 调仓次数
        avg_hold = n / max(trades, 1)

        # 基准: 用 daily_benchmark 算全测试期买入持有
        if self.daily_benchmark:
            buy_hold = np.prod(1 + np.array(self.daily_benchmark)) - 1
        else:
            buy_hold = 0

        self.metrics = {
            "code": self.code,
            "samples": n,
            "direction_accuracy": direction_acc,
            "rank_ic": ic,
            "total_return": total_ret,
            "cagr": cagr,
            "max_drawdown": max_dd,
            "num_trades": int(trades),
            "avg_hold_days": round(avg_hold, 1),
            "buy_hold_return": buy_hold,
            "full_buy_hold": self.full_buy_hold,
            "strategy_mode": self.strategy_mode,
            "avg_prediction": float(self.results["predicted"].mean()),
            "avg_actual": float(self.results["actual"].mean()),
            "pred_min": float(self.results["predicted"].min()),
            "pred_max": float(self.results["predicted"].max()),
            "pred_std": float(self.results["predicted"].std()),
            "actual_std": float(self.results["actual"].std()),
            "weight_min": float(pd.Series(self.positions).min()),
            "weight_max": float(pd.Series(self.positions).max()),
        }

    def report(self) -> str:
        """生成中文回测报告。"""
        m = self.metrics
        lines = [
            f"个股回测报告: {m['code']}",
            f"━━━━━━━━━━━━━━━━━━━━",
            f"策略模式  : {m.get('strategy_mode', '-')}",
            f"测试期买入持有: {m['buy_hold_return']:+.2%}",
            f"策略收益  : {m['total_return']:+.2%} (仅在测试期交易)",
            f"全下载区间买入持有: {m.get('full_buy_hold', 0):+.2%} (背景参考)",
            f"回测样本  : {m['samples']} 天",
            f"方向准确率: {m['direction_accuracy']:.1%}",
            f"Rank IC   : {m['rank_ic']:.4f}",
            f"策略收益  : {m['total_return']:+.2%}",
            f"年化收益  : {m['cagr']:+.2%}",
            f"最大回撤  : {m['max_drawdown']:.2%}",
            f"买入持有  : {m['buy_hold_return']:+.2%}",
            f"交易次数  : {m.get('num_trades','?')} 次",
            f"平均持仓  : {m.get('avg_hold_days','?')} 天",
            f"预测范围  : {m['pred_min']:+.4f} ~ {m['pred_max']:+.4f}",
            f"仓位范围  : {m['weight_min']:+.2f} ~ {m['weight_max']:+.2f}",
            f"平均预测  : {m['avg_prediction']:+.4f}",
            f"平均实际  : {m['avg_actual']:+.4f}",
        ]
        return "\n".join(lines)


# ================================================================
# 测试
# ================================================================
if __name__ == "__main__":
    codes = sys.argv[1:] if len(sys.argv) > 1 else ["600105", "603308"]
    for code in codes:
        print()
        bt = StockWalkForward(code, train_window=500, test_window=20)
        try:
            bt.run()
            print(bt.report())
        except Exception as e:
            print(f"  {code} FAIL: {e}")
