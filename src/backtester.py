"""
策略回测模块
============
- 多空等权：每日做多预测得分最高的 Top-K 股票
- 指标：年化收益、最大回撤、夏普比率、胜率
- 输出资金曲线、回撤曲线
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from tqdm import tqdm


class Backtester:
    """
    向量化回测引擎。
    策略：每 N 个交易日调仓，等权做多模型预测得分最高的 Top-K 只股票。
    """

    def __init__(self,
                 top_k: int = 10,
                 initial_cash: float = 1_000_000,
                 rebalance_freq: int = 1,
                 commission: float = 0.0003,
                 slippage: float = 0.0001,
                 stamp_duty: float = 0.0005,
                 limit_threshold: float = 0.095):
        """
        top_k          : 做多的股票数量
        initial_cash   : 初始资金
        rebalance_freq : 调仓频率（交易日），1=每日调仓
        commission     : 单边佣金费率
        slippage       : 滑点费率
        stamp_duty     : 卖出印花税费率
        limit_threshold : 疑似涨跌停阈值，触及时不强制换仓
        """
        self.top_k = top_k
        self.initial_cash = initial_cash
        self.rebalance_freq = rebalance_freq
        self.commission = commission
        self.slippage = slippage
        self.stamp_duty = stamp_duty
        self.limit_threshold = limit_threshold

        # 回测结果
        self.equity_curve = None       # 每日净值
        self.trade_log = None          # 调仓记录
        self.metrics = {}              # 绩效指标

    # ================================================================
    # 1. 准备回测数据
    # ================================================================
    def prepare_data(self, df: pd.DataFrame, prediction_col: str = "prediction"):
        """
        整理回测所需的日线面板数据。
        输入 df 需包含: date, code, close, prediction
        返回 pivot 格式的价格和预测矩阵。
        """
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values(["date", "code"]).reset_index(drop=True)

        close_matrix = df.pivot(index="date", columns="code", values="close")
        pred_matrix = df.pivot(index="date", columns="code", values=prediction_col)

        return close_matrix, pred_matrix

    # ================================================================
    # 2. 生成调仓信号
    # ================================================================
    def _generate_signals(self, pred_matrix: pd.DataFrame):
        """
        每日选出预测得分最高的 top_k 只股票，生成持仓矩阵。
        持仓矩阵: 1 = 持有, 0 = 不持有
        """
        dates = pred_matrix.index
        codes = pred_matrix.columns
        k = min(self.top_k, len(codes))  # 不超过可用股票数

        holdings = pd.DataFrame(0.0, index=dates, columns=codes)

        for i, date in enumerate(dates):
            if i % self.rebalance_freq != 0 and i > 0:
                # 非调仓日：复制上日持仓
                holdings.iloc[i] = holdings.iloc[i - 1]
            else:
                # 调仓日：选 top_k
                scores = pred_matrix.loc[date].dropna()
                if len(scores) == 0:
                    continue  # 无有效预测，空仓
                if len(scores) < k:
                    top_codes = scores.sort_values(ascending=False).index.tolist()
                else:
                    top_codes = scores.sort_values(ascending=False).head(k).index.tolist()

                holdings.loc[date, top_codes] = 1.0 / len(top_codes)  # 等权

        return holdings

    # ================================================================
    # 3. 运行回测
    # ================================================================
    def run(self, df: pd.DataFrame, prediction_col: str = "prediction") -> dict:
        """
        主回测流程。
        df 需包含: date, code, close, {prediction_col}
        """
        print("=" * 60)
        print("  策略回测")
        print("=" * 60)
        print(f"  Top-K       : {self.top_k}")
        print(f"  初始资金    : {self.initial_cash:,.0f}")
        print(f"  调仓频率    : {self.rebalance_freq} 天")
        print(f"  手续费+滑点 : {(self.commission + self.slippage) * 100:.2f}%")
        print(f"  卖出印花税  : {self.stamp_duty * 100:.2f}%")

        # 准备数据
        close_matrix, pred_matrix = self.prepare_data(df, prediction_col)
        print(f"  回测区间    : {close_matrix.index[0].date()} ~ {close_matrix.index[-1].date()}")
        print(f"  交易日数    : {len(close_matrix)}")
        print(f"  股票池      : {len(close_matrix.columns)} 只")

        # T 日收盘信号，T+1 收盘近似成交，收益从 T+1 到 T+2 开始计算。
        signals = self._generate_signals(pred_matrix)
        stock_return = close_matrix.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        holdings = self._apply_execution_constraints(signals.shift(2).fillna(0.0), close_matrix, stock_return)

        gross_return = (holdings * stock_return).sum(axis=1)
        prev_holdings = holdings.shift(1).fillna(0.0)
        turnover = (holdings - prev_holdings).abs().sum(axis=1)
        sell_turnover = (prev_holdings - holdings).clip(lower=0).sum(axis=1)
        cost = turnover * (self.commission + self.slippage) + sell_turnover * self.stamp_duty
        portfolio_return = gross_return - cost
        portfolio_return.iloc[0] = 0.0

        # 资金曲线
        equity = (1 + portfolio_return).cumprod()
        equity.iloc[0] = 1.0  # 起点归一化
        equity = equity * self.initial_cash

        self.equity_curve = equity
        self.daily_return = portfolio_return
        self.holdings = holdings
        self.signals = signals

        # 交易记录
        self.trade_log = self._build_trade_log(holdings, close_matrix)

        # 计算指标
        self.metrics = self._compute_metrics(portfolio_return, equity)
        self._print_metrics()

        return self.metrics

    def _apply_execution_constraints(self, desired, close_matrix, stock_return):
        """
        将 T+1 目标仓位转成可执行仓位。
        日线级别无法精确撮合；这里保守处理缺价和疑似涨跌停，不在该股上调仓。
        """
        actual = pd.DataFrame(0.0, index=desired.index, columns=desired.columns)
        for i, date in enumerate(desired.index):
            if i == 0:
                continue
            prev = actual.iloc[i - 1].copy()
            target = desired.iloc[i].copy()
            missing_price = close_matrix.iloc[i].isna()
            limit_locked = stock_return.iloc[i].abs() >= self.limit_threshold
            blocked = missing_price | limit_locked
            target[blocked] = prev[blocked]
            total = target.sum()
            if total > 1.0:
                target = target / total
            actual.iloc[i] = target
        return actual

    # ================================================================
    # 4. 交易日志
    # ================================================================
    def _build_trade_log(self, holdings, close_matrix):
        """记录每次调仓的持仓变化。"""
        rebalance_dates = holdings.index[::self.rebalance_freq]
        records = []

        for date in rebalance_dates:
            weights = holdings.loc[date]
            held = weights[weights > 0].index.tolist()
            records.append({
                "date": date,
                "n_holdings": len(held),
                "holdings": ",".join(held),
                "weights": ",".join([f"{w:.2%}" for w in weights[held]]),
            })

        return pd.DataFrame(records)

    # ================================================================
    # 5. 绩效指标
    # ================================================================
    def _compute_metrics(self, daily_return: pd.Series, equity: pd.Series) -> dict:
        """计算核心绩效指标。"""
        returns = daily_return.dropna()

        if len(returns) == 0:
            return {}

        n_days = len(returns)
        n_years = n_days / 252

        # 年化收益率
        total_return = equity.iloc[-1] / equity.iloc[0] - 1
        cagr = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0

        # 年化波动率
        annual_vol = returns.std() * np.sqrt(252)

        # 夏普比率 (无风险利率=0.02)
        rf = 0.02
        sharpe = (cagr - rf) / annual_vol if annual_vol > 0 else 0.0

        # 最大回撤
        rolling_max = equity.expanding().max()
        drawdown = (equity - rolling_max) / rolling_max
        max_drawdown = drawdown.min()

        # 最大回撤持续期
        dd_end = drawdown.idxmin()
        dd_start = equity.loc[:dd_end].idxmax() if pd.notna(dd_end) else None
        dd_duration = (dd_end - dd_start).days if dd_start and dd_end else 0

        # Calmar 比率
        calmar = cagr / abs(max_drawdown) if max_drawdown and max_drawdown != 0 else 0.0

        # 胜率
        win_rate = (returns > 0).mean()

        # 盈亏比
        avg_win = returns[returns > 0].mean() if (returns > 0).any() else 0
        avg_loss = abs(returns[returns < 0].mean()) if (returns < 0).any() else 0
        profit_loss_ratio = avg_win / avg_loss if avg_loss > 0 else 0.0

        metrics = {
            "total_return": total_return,
            "cagr": cagr,
            "annual_volatility": annual_vol,
            "sharpe_ratio": sharpe,
            "max_drawdown": max_drawdown,
            "max_drawdown_duration_days": dd_duration,
            "calmar_ratio": calmar,
            "win_rate": win_rate,
            "profit_loss_ratio": profit_loss_ratio,
            "n_trading_days": n_days,
            "n_years": round(n_years, 2),
            "final_equity": equity.iloc[-1],
            "returns": returns,
            "equity": equity,
            "drawdown": drawdown,
        }
        return metrics

    def _print_metrics(self):
        """打印关键指标。"""
        m = self.metrics
        print(f"\n  {'指标':<20} {'数值':>15}")
        print(f"  {'-' * 35}")
        print(f"  {'累计收益率':<20} {m['total_return']:>14.2%}")
        print(f"  {'年化收益率':<20} {m['cagr']:>14.2%}")
        print(f"  {'年化波动率':<20} {m['annual_volatility']:>14.2%}")
        print(f"  {'夏普比率':<20} {m['sharpe_ratio']:>14.2f}")
        print(f"  {'最大回撤':<20} {m['max_drawdown']:>14.2%}")
        print(f"  {'Calmar比率':<20} {m['calmar_ratio']:>14.2f}")
        print(f"  {'胜率':<20} {m['win_rate']:>14.2%}")
        print(f"  {'盈亏比':<20} {m['profit_loss_ratio']:>14.2f}")
        print(f"  {'最终权益':<20} {m['final_equity']:>14,.0f}")

    # ================================================================
    # 6. 基准对比 (等权持有全部股票)
    # ================================================================
    def benchmark(self, close_matrix: pd.DataFrame):
        """等权持有全部股票的基准组合。"""
        equal_ret = close_matrix.pct_change(fill_method=None).mean(axis=1).fillna(0.0)
        equity = (1 + equal_ret).cumprod() * self.initial_cash
        equity.iloc[0] = self.initial_cash

        total_return = equity.iloc[-1] / equity.iloc[0] - 1
        n_years = len(equity) / 252
        cagr = (1 + total_return) ** (1 / n_years) - 1
        rolling_max = equity.expanding().max()
        drawdown = (equity - rolling_max) / rolling_max
        max_dd = drawdown.min()

        return {
            "cagr": cagr,
            "max_drawdown": max_dd,
            "equity": equity,
            "drawdown": drawdown,
        }

    @staticmethod
    def evaluate_topk_events(df: pd.DataFrame,
                             prediction_col: str = "prediction",
                             top_ks=(3, 5, 10),
                             horizons=(1, 3, 5)) -> pd.DataFrame:
        """
        评价“候选池精排/飞书提醒”质量。

        输入需要包含 date/code/close/prediction。输出按 horizon + top_k 统计：
        - 平均未来收益
        - 胜率
        - 平均最大回撤
        - Precision@K：未来收益进入当日 Top 20% 的比例
        """
        work = df.copy()
        work["date"] = pd.to_datetime(work["date"])
        work = work.sort_values(["code", "date"]).reset_index(drop=True)

        records = []
        for h in horizons:
            ret_col = f"future_return_{h}"
            dd_col = f"future_max_drawdown_{h}"
            if ret_col not in work.columns:
                work[ret_col] = work.groupby("code")["close"].transform(lambda s, n=h: s.shift(-n) / s - 1)

            forward_path = []
            for i in range(1, h + 1):
                forward_path.append(
                    work.groupby("code")["close"].transform(lambda s, n=i: s.shift(-n) / s - 1)
                )
            work[dd_col] = pd.concat(forward_path, axis=1).min(axis=1)
            work[f"top20_hit_{h}"] = (
                work.groupby("date")[ret_col].rank(ascending=False, pct=True) <= 0.20
            )

            for k in top_ks:
                daily = []
                for _, g in work.dropna(subset=[prediction_col, ret_col]).groupby("date"):
                    top = g.sort_values(prediction_col, ascending=False).head(k)
                    if top.empty:
                        continue
                    daily.append({
                        "future_return": top[ret_col].mean(),
                        "win_rate": (top[ret_col] > 0).mean(),
                        "max_drawdown": top[dd_col].mean(),
                        "precision_at_k": top[f"top20_hit_{h}"].mean(),
                    })
                if not daily:
                    continue
                m = pd.DataFrame(daily)
                records.append({
                    "horizon": h,
                    "top_k": k,
                    "avg_future_return": m["future_return"].mean(),
                    "win_rate": m["win_rate"].mean(),
                    "avg_max_drawdown": m["max_drawdown"].mean(),
                    "precision_at_k": m["precision_at_k"].mean(),
                    "n_days": len(m),
                })

        return pd.DataFrame(records)


# ================================================================
# 测试入口
# ================================================================
if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import pandas as pd
    from config.settings import DATA_PROCESSED_DIR

    # 读取特征工程输出，用 close 列作为 demo 演示
    df = pd.read_csv(
        os.path.join(DATA_PROCESSED_DIR, "features_labeled.csv"),
        dtype={"code": str},
    )
    df["date"] = pd.to_datetime(df["date"])
    print(f"加载特征数据: {df.shape}")

    # 3 种信号源示例
    print("\n--- 信号源: 1日完美先见 ---")
    df["pred_1d"] = df.groupby("code")["close"].transform(lambda s: s.shift(-1) / s - 1)
    bt = Backtester(top_k=3, initial_cash=1_000_000, rebalance_freq=1)
    bt.run(df, prediction_col="pred_1d")

    print("\n--- 信号源: 5日完美先见 + 5日调仓 ---")
    bt5 = Backtester(top_k=3, initial_cash=1_000_000, rebalance_freq=5)
    bt5.run(df, prediction_col="future_return")

    print("\n--- 信号源: 随机 ---")
    np.random.seed(42)
    df["pred_random"] = np.random.randn(len(df)) * 0.01
    bt_r = Backtester(top_k=3, initial_cash=1_000_000, rebalance_freq=1)
    bt_r.run(df, prediction_col="pred_random")
