"""
因子预处理与特征工程模块
=========================
- 缺失值处理（前向填充 + 0 填充）
- 极值处理（MAD 中位数去极值法）
- 板块/市场状态/候选池特征
- 标准化（Z-score 截面标准化）
- 标签生成（强势候选池分类、三分类、可交易上涨段、回归）
"""

import zlib
import numpy as np
import pandas as pd
from tqdm import tqdm


class FeatureEngine:
    """
    因子预处理流水线。
    输入: data_loader 输出的原始行情 DataFrame
    输出: 清洗后、带标签的因子 DataFrame，可直接喂入模型
    """

    def __init__(self,
                 forward_period: int = 5,
                 label_type: str = "top20",
                 top_quantile: float = 0.20,
                 bottom_quantile: float = 0.20,
                 trade_up_threshold: float = 0.03,
                 trade_dd_threshold: float = -0.025,
                 mad_n: float = 3.0,
                 drop_threshold: float = 0.6):
        """
        forward_period: 未来 N 个交易日，用于生成预测标签
        label_type    :
          - "top20": 未来 N 日收益进入截面 Top 20%
          - "relative": 是否跑赢截面均值
          - "trinary": 下跌/震荡/上涨三分类 (0/1/2)
          - "trade_segment": 是否出现可交易上涨段
          - "regression": 超额收益回归
          - "classification": 兼容旧版，等同 "relative"
        mad_n         : MAD 去极值的倍数，默认 ±3 倍
        drop_threshold: 缺失比例超过此阈值的列直接丢弃
        """
        self.forward_period = forward_period
        self.label_type = label_type
        self.top_quantile = top_quantile
        self.bottom_quantile = bottom_quantile
        self.trade_up_threshold = trade_up_threshold
        self.trade_dd_threshold = trade_dd_threshold
        self.mad_n = mad_n
        self.drop_threshold = drop_threshold

        # 记录每列的 MAD 中位数和 MAD 值（用于后续新数据复用）
        self.mad_params = {}

    # ================================================================
    # 1. 缺失值处理
    # ================================================================
    def handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        三步策略：
          a) 缺失率过高的列直接丢弃
          b) 按股票分组，对时序列只做前向填充（ffill）
          c) 剩余缺失填 0，避免用全样本均值或未来值补历史
        """
        print("[INFO] 缺失值处理...")
        df = df.copy()

        # 因子列（排除日期、code、name）
        exclude_cols = {"date", "code", "name", "sector_bucket"}
        factor_cols = [c for c in df.columns if c not in exclude_cols]

        print(f"  -> 因子列数: {len(factor_cols)}")
        print(f"  -> 处理前总缺失数: {df[factor_cols].isnull().sum().sum()}")

        df = df.sort_values(["code", "date"]).reset_index(drop=True)

        # ---- a) 先丢弃缺失率过高的列 ----
        missing_ratio = df[factor_cols].isnull().mean()
        drop_cols = missing_ratio[missing_ratio > self.drop_threshold].index.tolist()
        if drop_cols:
            print(f"  -> 丢弃缺失率>{self.drop_threshold}的列: {drop_cols}")
            df = df.drop(columns=drop_cols)
            factor_cols = [c for c in factor_cols if c not in drop_cols]

        # ---- b) 只做前向填充，禁止 bfill 使用未来数据 ----
        for col in factor_cols:
            if df[col].isnull().any():
                df[col] = df.groupby("code")[col].transform(
                    lambda s: s.ffill()
                )

        after_ffill = df[factor_cols].isnull().sum().sum()
        print(f"  -> ffill 后剩余缺失: {after_ffill}")

        # ---- c) 剩余缺失来自样本开头或全空列，填 0，不引用未来/全样本均值 ----
        for col in factor_cols:
            if df[col].isnull().any():
                df[col] = df[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)

        after_fill = df[factor_cols].isnull().sum().sum()
        print(f"  -> 0 填充后剩余缺失: {after_fill}")

        # 兜底：删除仍含 NaN 的行（不应该有）
        before = len(df)
        df = df.dropna(subset=factor_cols)
        if len(df) < before:
            print(f"  -> 删除 {before - len(df)} 行含 NaN 记录")

        return df

    # ================================================================
    # 2. 极值处理（MAD 中位数去极值法）
    # ================================================================
    def handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        MAD (Median Absolute Deviation) 去极值：
        对每只股票的每个因子使用滚动历史窗口处理，避免全历史统计量泄漏未来。
        """
        print(f"[INFO] MAD 去极值 (n={self.mad_n})...")
        df = df.copy()

        exclude_cols = {"date", "code", "name", "sector_bucket"}
        factor_cols = [c for c in df.columns if c not in exclude_cols]

        for col in tqdm(factor_cols, desc="MAD去极值"):
            def _mad_clip(series):
                if series.isnull().all():
                    return series
                median = series.rolling(252, min_periods=20).median()
                median = median.fillna(series.expanding(min_periods=1).median())
                deviation = (series - median).abs()
                mad = deviation.rolling(252, min_periods=20).median()
                mad = mad.fillna(deviation.expanding(min_periods=1).median())
                mad = mad.replace(0, np.nan)
                lower = median - self.mad_n * mad
                upper = median + self.mad_n * mad
                clipped = series.where(mad.isna(), series.clip(lower, upper))
                return clipped

            df[col] = df.groupby("code")[col].transform(_mad_clip)

        print(f"  -> MAD 去极值完成")

        return df

    # ================================================================
    # 3. 标准化（Z-score 截面标准化）
    # ================================================================
    def standardize(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        截面标准化：在每个交易日，对每只股票的所有因子做 Z-score。
        z = (x - mean) / std
        mean 和 std 在同一天的横截面上计算（cross-sectional）。
        注意：不标准化 label / future_return / close（这些是目标或原始值）。
        """
        print("[INFO] Z-score 截面标准化...")
        df = df.copy()

        exclude_cols = {
            "date", "code", "name", "label", "future_return",
            "excess_return", "market_return", "close",
            "sector_bucket", "candidate_pool", "is_normal_account_stock",
        }
        factor_cols = [
            c for c in df.columns
            if c not in exclude_cols
            and not c.startswith("future_return_")
            and not c.startswith("label_")
            and c not in {"future_rank_pct", "future_max_return", "future_min_return"}
        ]

        # 按日期分组做截面标准化，保留原始列结构
        result_list = []
        for date, group in tqdm(df.groupby("date"), desc="截面标准化"):
            for col in factor_cols:
                mean = group[col].mean()
                std = group[col].std()
                if std and std > 0:
                    group[col] = (group[col] - mean) / std
                else:
                    group[col] = 0.0
            result_list.append(group)

        df = pd.concat(result_list, ignore_index=True)
        print("  -> 标准化完成")
        return df

    # ================================================================
    # 4. 板块、市场状态、候选池特征
    # ================================================================
    @staticmethod
    def _normal_account_stock(code: str) -> bool:
        code = str(code).zfill(6)
        return code.startswith(("600", "601", "603", "605", "000", "001", "002"))

    @staticmethod
    def _sector_key(row: pd.Series) -> str:
        for col in ("industry", "sector", "板块", "行业"):
            if col in row and pd.notna(row[col]) and str(row[col]).strip():
                return str(row[col]).strip()

        code = str(row.get("code", "")).zfill(6)
        if code.startswith(("600", "601", "603", "605")):
            return "sh_main"
        if code.startswith(("000", "001", "002")):
            return "sz_main"
        if code.startswith(("300", "301")):
            return "chinext"
        if code.startswith(("688", "689")):
            return "star"
        if code.startswith(("8", "4", "9")):
            return "bse"
        return "other"

    @staticmethod
    def _stable_id(value: str) -> int:
        return zlib.crc32(str(value).encode("utf-8")) % 10000

    def add_context_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        补充 A 股更关键的上下文特征：
          - 板块/市场段代理强弱
          - 板块成交放大、上涨家数比例、资金流代理
          - 个股在板块内排名、相对板块动量
          - 市场状态分层
          - 候选池过滤标记

        如果数据中有 point-in-time 的 industry/sector 列，会优先使用；
        否则用代码市场段作为稳定代理，避免用今天板块成分回填历史。
        """
        print("[INFO] 添加板块/市场状态/候选池特征...")
        df = df.copy()
        df = df.sort_values(["date", "code"]).reset_index(drop=True)

        if "pct_change" not in df.columns:
            df["pct_change"] = df.groupby("code")["close"].pct_change() * 100
        df["pct_change"] = pd.to_numeric(df["pct_change"], errors="coerce")

        liquidity_col = "amount" if "amount" in df.columns else "volume"
        if liquidity_col not in df.columns:
            df[liquidity_col] = 0.0
        df["liquidity_value"] = pd.to_numeric(df[liquidity_col], errors="coerce").fillna(0.0)

        df["sector_bucket"] = df.apply(self._sector_key, axis=1)
        df["sector_id"] = df["sector_bucket"].map(self._stable_id)

        # 板块截面特征
        grp = df.groupby(["date", "sector_bucket"], sort=False)
        df["sector_return_mean"] = grp["pct_change"].transform("mean")
        df["sector_amount_sum"] = grp["liquidity_value"].transform("sum")
        df["sector_up_ratio"] = grp["pct_change"].transform(lambda s: (s > 0).mean())
        df["sector_money_flow_proxy"] = grp.apply(
            lambda g: (g["liquidity_value"] * g["pct_change"].fillna(0) / 100).sum()
        ).reindex(pd.MultiIndex.from_frame(df[["date", "sector_bucket"]])).to_numpy()

        sector_daily = (
            df[["date", "sector_bucket", "sector_return_mean", "sector_amount_sum"]]
            .drop_duplicates(["date", "sector_bucket"])
            .sort_values(["sector_bucket", "date"])
        )
        sector_daily["sector_amount_ma20"] = (
            sector_daily.groupby("sector_bucket")["sector_amount_sum"]
            .transform(lambda s: s.rolling(20, min_periods=3).mean())
        )
        sector_daily["sector_amount_ratio"] = (
            sector_daily["sector_amount_sum"] /
            sector_daily["sector_amount_ma20"].replace(0, np.nan)
        )
        sector_daily["sector_return_rank_pct"] = (
            sector_daily.groupby("date")["sector_return_mean"]
            .rank(ascending=False, pct=True)
        )
        df = df.merge(
            sector_daily[["date", "sector_bucket", "sector_amount_ratio", "sector_return_rank_pct"]],
            on=["date", "sector_bucket"],
            how="left",
        )

        df["stock_vs_sector_momentum"] = df["pct_change"] - df["sector_return_mean"]
        df["stock_sector_rank_pct"] = (
            df.groupby(["date", "sector_bucket"])["pct_change"]
            .rank(ascending=False, pct=True)
        )

        # 市场状态特征
        market = df.groupby("date").agg(
            market_return=("pct_change", "mean"),
            market_up_ratio=("pct_change", lambda s: (s > 0).mean()),
            market_amount=("liquidity_value", "sum"),
            limit_up_count=("pct_change", lambda s: (s >= 9.5).sum()),
        ).sort_index()
        market["market_amount_ma20"] = market["market_amount"].rolling(20, min_periods=3).mean()
        market["market_amount_ratio"] = market["market_amount"] / market["market_amount_ma20"].replace(0, np.nan)
        market["market_volatility_20"] = market["market_return"].rolling(20, min_periods=5).std()
        market["market_index_proxy"] = (1 + market["market_return"].fillna(0) / 100).cumprod()
        market["market_ma20_bull"] = (
            market["market_index_proxy"] >
            market["market_index_proxy"].rolling(20, min_periods=5).mean()
        ).astype(float)
        market["market_ma60_bull"] = (
            market["market_index_proxy"] >
            market["market_index_proxy"].rolling(60, min_periods=20).mean()
        ).astype(float)
        market["market_regime_score"] = (
            market["market_ma20_bull"] +
            market["market_ma60_bull"] +
            (market["market_up_ratio"] > 0.55).astype(float) +
            (market["market_amount_ratio"] > 1.05).astype(float)
        )
        market["market_regime"] = np.select(
            [market["market_regime_score"] >= 3, market["market_regime_score"] <= 1],
            [1.0, -1.0],
            default=0.0,
        )
        df = df.merge(market.reset_index(), on="date", how="left")

        # 候选池：先排除低流动性、弱板块、弱趋势。
        # 不在训练阶段硬排除创业板/科创板；账户可交易范围应在实盘提醒层处理。
        liq_rank = df.groupby("date")["liquidity_value"].rank(ascending=False, pct=True)
        trend_ok = pd.Series(True, index=df.index)
        if "ema_50_bias" in df.columns:
            trend_ok = pd.to_numeric(df["ema_50_bias"], errors="coerce").fillna(0) > -0.08
        elif "ema_50" in df.columns:
            trend_ok = df["close"] >= pd.to_numeric(df["ema_50"], errors="coerce").fillna(df["close"]) * 0.92

        df["is_normal_account_stock"] = df["code"].map(self._normal_account_stock).astype(float)
        df["candidate_pool"] = (
            (liq_rank <= 0.90) &
            (df["sector_return_rank_pct"].fillna(1.0) <= 0.85) &
            trend_ok.fillna(True)
        ).astype(float)

        added = [
            "sector_return_mean", "sector_return_rank_pct", "sector_amount_ratio",
            "sector_up_ratio", "sector_money_flow_proxy", "stock_sector_rank_pct",
            "stock_vs_sector_momentum", "market_regime", "market_up_ratio",
            "market_amount_ratio", "market_volatility_20", "limit_up_count",
            "candidate_pool",
        ]
        print(f"  -> 上下文特征完成: {len(added)} 个核心字段")
        return df

    # ================================================================
    # 5. 标签生成
    # ================================================================
    def generate_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        生成预测标签。默认不再预测“涨多少”，而是预测未来是否进入强势候选池。
        """
        print(f"[INFO] 生成标签: forward_period={self.forward_period}, "
              f"type={self.label_type}")
        df = df.copy()
        df = df.sort_values(["code", "date"]).reset_index(drop=True)

        horizons = sorted(set([1, 3, 5, self.forward_period]))
        for h in horizons:
            df[f"future_return_{h}"] = (
                df.groupby("code")["close"]
                .transform(lambda s, n=h: s.shift(-n) / s - 1)
            )
            df[f"future_return_{h}"] = df[f"future_return_{h}"].replace([np.inf, -np.inf], np.nan)

        df["future_return"] = df[f"future_return_{self.forward_period}"]
        df["future_return"] = df["future_return"].replace([np.inf, -np.inf], np.nan)

        # 截面等权市场均值（用持仓池内所有股票计算，替代沪深300指数）
        df["market_return"] = df.groupby("date")["future_return"].transform("mean")

        # 超额收益 = 个股收益 - 市场均值
        df["excess_return"] = df["future_return"] - df["market_return"]

        df["future_rank_pct"] = df.groupby("date")["future_return"].rank(ascending=False, pct=True)
        df["label_top20"] = (df["future_rank_pct"] <= self.top_quantile).astype(float)
        df["label_bottom20"] = (df["future_rank_pct"] >= 1 - self.bottom_quantile).astype(float)
        df.loc[df["future_return"].isna(), ["label_top20", "label_bottom20"]] = np.nan

        forward_returns = []
        for i in range(1, self.forward_period + 1):
            forward_returns.append(
                df.groupby("code")["close"].transform(lambda s, n=i: s.shift(-n) / s - 1)
            )
        future_path = pd.concat(forward_returns, axis=1)
        df["future_max_return"] = future_path.max(axis=1)
        df["future_min_return"] = future_path.min(axis=1)
        df["label_trade_segment"] = (
            (df["future_max_return"] >= self.trade_up_threshold) &
            (df["future_min_return"] >= self.trade_dd_threshold)
        ).astype(float)
        df.loc[df["future_return"].isna(), "label_trade_segment"] = np.nan
        df["label_trinary"] = np.select(
            [df["label_top20"].eq(1), df["label_bottom20"].eq(1)],
            [2, 0],
            default=1,
        ).astype(float)
        df.loc[df["future_return"].isna(), "label_trinary"] = np.nan

        label_type = self.label_type.lower()
        if label_type in ("classification", "relative"):
            df["label"] = (df["excess_return"] > 0).astype(float)
            df.loc[df["future_return"].isna(), "label"] = np.nan
            print("  -> 标签: 是否跑赢截面均值")
        elif label_type == "top20":
            df["label"] = df["label_top20"]
            print(f"  -> 标签: 未来收益 Top {self.top_quantile:.0%}")
        elif label_type == "trinary":
            df["label"] = df["label_trinary"]
            print("  -> 标签: 三分类 0=下跌/弱势, 1=震荡, 2=上涨/强势")
        elif label_type == "trade_segment":
            df["label"] = df["label_trade_segment"]
            print(f"  -> 标签: 可交易上涨段 max>={self.trade_up_threshold:.1%}, "
                  f"min>={self.trade_dd_threshold:.1%}")
        else:
            df["label"] = df["excess_return"]
            exc_mean = df["excess_return"].mean()
            exc_std = df["excess_return"].std()
            print(f"  -> 回归标签 (超额收益): mean={exc_mean:.4f}, "
                  f"std={exc_std:.4f}")

        counts = df["label"].value_counts(dropna=False).sort_index()
        print(f"  -> 标签分布: {counts.to_dict()}")

        # 删除无法计算标签的尾部行
        before = len(df)
        df = df.dropna(subset=["label"])
        print(f"  -> 有效标签样本: {len(df)} (丢弃 {before - len(df)} 行尾部数据)")

        return df

    # ================================================================
    # 6. 全流程
    # ================================================================
    def run(self, df: pd.DataFrame, save_csv: bool = True) -> pd.DataFrame:
        """
        主流水线：
          1) code 列规范化
          2) 添加板块/市场状态/候选池特征
          3) 缺失值处理
          4) 极值处理
          5) 标签生成
          6) 标准化
          6) 保存至 data/processed/
        """
        print("=" * 60)
        print("  特征工程流水线开始")
        print("=" * 60)

        # 确保 code 为字符串格式（修复从 CSV 读取时丢失的前导零）
        df = df.copy()
        df["code"] = df["code"].astype(str).str.zfill(6)
        df["date"] = pd.to_datetime(df["date"])

        print(f"[INPUT] 原始数据: {df.shape[0]} 行 × {df.shape[1]} 列, "
              f"{df['code'].nunique()} 只股票")

        # Step 1: 上下文特征
        df = self.add_context_features(df)

        # Step 1: 缺失值
        df = self.handle_missing(df)

        # Step 2: 极值
        df = self.handle_outliers(df)

        # Step 3: 标签（在标准化之前，用原始价格计算未来收益率）
        df = self.generate_labels(df)

        # Step 4: 标准化（仅标准化因子列，保留 date/code/label/close）
        df = self.standardize(df)

        # Step 5: 保存
        if save_csv:
            import os
            from config.settings import DATA_PROCESSED_DIR
            os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
            save_path = os.path.join(DATA_PROCESSED_DIR, "features_labeled.csv")
            df.to_csv(save_path, index=False, encoding="utf-8-sig")
            print(f"[INFO] 处理后数据已保存至: {save_path}")

        print(f"[OUTPUT] 处理后数据: {df.shape[0]} 行 × {df.shape[1]} 列")
        print("=" * 60)
        return df


if __name__ == "__main__":
    from data_loader import quick_test
    raw = quick_test(5, source="tx")
    engine = FeatureEngine(forward_period=5, label_type="top20")
    processed = engine.run(raw, save_csv=True)
    print(processed.head(10))
