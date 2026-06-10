# -*- coding: utf-8 -*-
"""
个股预测工具
============
输入股票代码，基于已训练模型 + 已处理数据，给出个股在沪深300中的截面评分和排名。
秒级响应，无需重新下载数据。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.ml_model import MLModel
from config.settings import DATA_PROCESSED_DIR, OUTPUT_MODELS_DIR


class StockPredictor:
    """
    个股预测器。
    复用 feature_engine 输出的 features_labeled.csv 做截面基准，
    已训练模型对最新交易日所有股票打分排名，查询目标股票的位次。
    """

    def __init__(self, model_path: str = None, data_path: str = None):
        model_path = model_path or os.path.join(OUTPUT_MODELS_DIR, "xgboost_model.pkl")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型不存在: {model_path}")

        data_path = data_path or os.path.join(DATA_PROCESSED_DIR, "features_labeled.csv")
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"处理后数据不存在: {data_path}")

        # 加载双模型（回归+分类）
        self.ml = MLModel()
        self.ml.load_model(model_path)

        # 加载全量处理后数据
        self.df = pd.read_csv(data_path, dtype={"code": str})
        self.df["date"] = pd.to_datetime(self.df["date"])

        # 对最新交易日所有股票打分（幅度 + 概率）
        self.min_signal_proba = float(self.ml.metadata.get("min_signal_proba", 0.60))
        self._score_latest()

    def _score_latest(self):
        """对最新交易日所有股票进行双模型打分。"""
        latest_date = self.df["date"].max()
        latest = self.df[self.df["date"] == latest_date].copy()

        if latest.empty:
            raise RuntimeError(f"处理后数据中无 {latest_date} 的数据")

        # 回归模型预测幅度
        scores = self.ml.predict(latest)
        # 分类模型预测上涨概率
        probas = self.ml.predict_proba(latest) if self.ml.best_clf else np.full(len(latest), 0.5)

        self.latest_date = latest_date
        self.scores_df = pd.DataFrame({
            "code": latest["code"].values,
            "close": latest["close"].values,
            "score": scores,                     # 预期涨跌幅度
            "prob_up": np.clip(probas, 0, 1),    # 上涨概率
        })
        self.scores_df = self.scores_df.sort_values("score", ascending=False).reset_index(drop=True)
        self.scores_df["rank"] = range(1, len(self.scores_df) + 1)
        self.scores_df["percentile"] = self.scores_df["rank"] / len(self.scores_df)
        self.score_mean = self.scores_df["score"].mean()
        self.score_std = self.scores_df["score"].std()

        print(f"[INFO] 最新截面: {latest_date.date()}，{len(self.scores_df)} 只股票，"
              f"score 均值={self.score_mean:.4f} std={self.score_std:.4f}")

    def _align_model_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """推理时按模型元数据对齐特征列：缺失补 0，多余丢弃。"""
        if not self.ml.feature_names:
            return df
        out = df.copy()
        meta_cols = [
            c for c in [
                "date", "code", "name", "label", "future_return",
                "excess_return", "market_return", "close", "sector_bucket",
            ]
            if c in out.columns
        ]
        for col in self.ml.feature_names:
            if col not in out.columns:
                out[col] = 0.0
        return out[meta_cols + self.ml.feature_names]

    def predict(self, stock_code: str) -> dict:
        """
        查询单只股票的最新预测。自动检测数据新鲜度。
        """
        code = str(stock_code).strip().zfill(6)

        # 监控股如果已经训练了单股专项模型，优先使用。它更适合回答
        # “这只股票自己的历史模式现在是否偏多/偏弱”。
        try:
            from src.per_stock_model import PerStockDailyModel
            per_stock = PerStockDailyModel(code)
            if per_stock.exists:
                per_stock.load()
                if per_stock.is_usable:
                    r = per_stock.predict_latest()
                    r["top10"] = self.scores_df.head(10)[["code", "score", "prob_up"]].to_dict("records")
                    r["peers"] = []
                    return r
                print(f"[INFO] 单股专项模型质量不足，退回全市场模型: {code} "
                      f"{per_stock.metadata.get('cv_summary', {})}")
        except Exception as e:
            print(f"[WARN] 单股专项模型不可用 {code}: {e}")

        # 如果缓存数据比今天旧，走实时下载
        cache_date = pd.Timestamp(self.latest_date).date()
        today = pd.Timestamp.now().date()
        if cache_date < today:
            return self._predict_any(code)

        match = self.scores_df[self.scores_df["code"] == code]

        if match.empty:
            return self._predict_any(code)

        row = match.iloc[0]
        n_total = len(self.scores_df)
        pct = row["percentile"]
        score_z = (row["score"] - self.score_mean) / self.score_std if self.score_std > 0 else 0
        prob = row.get("prob_up", 0.5)

        # 综合信号判定：高置信概率 + 候选池内靠前排名。
        if prob >= self.min_signal_proba and pct <= 0.20:
            signal, signal_desc = "[BUY++] Strong Candidate", "High confidence + top candidate rank"
        elif prob >= max(0.52, self.min_signal_proba - 0.05) and pct <= 0.35:
            signal, signal_desc = "[BUY] Watch", "Candidate pool positive"
        elif prob < 0.45 and pct >= 0.75:
            signal, signal_desc = "[SELL++] Sell", "Low prob + bottom rank"
        elif prob < 0.5 and pct >= 0.60:
            signal, signal_desc = "[SELL] Reduce", "Weak outlook"
        else:
            signal, signal_desc = "[HOLD] Hold/Watch", "Neutral"

        # 同行
        peers = self.scores_df[self.scores_df["code"] != code].copy()
        peers["score_diff"] = (peers["score"] - row["score"]).abs()
        peer_list = peers.nsmallest(5, "score_diff")[["code", "score", "prob_up"]]

        return {
            "code": code,
            "date": str(self.latest_date.date()),
            "close": row["close"],
            "score": np.clip(row["score"], -0.15, 0.15),  # 截断极端预测
            "score_z": score_z,
            "prob_up": prob,                  # 上涨概率 (分类)
            "rank": int(row["rank"]),
            "total_stocks": n_total,
            "percentile": pct,
            "signal": signal,
            "signal_desc": signal_desc,
            "top10": self.scores_df.head(10)[["code", "score", "prob_up"]].to_dict("records"),
            "peers": peer_list.to_dict("records"),
        }

    def _predict_any(self, code: str) -> dict:
        """兜底：下载非CSI300股票数据，与少量参考股一起截面评分。"""
        from src.data_loader import DataLoader
        from src.feature_engine import FeatureEngine

        # 下载目标股票 + 20只参考股（最近60天）
        ref_codes = self.scores_df["code"].head(20).tolist()
        if code not in ref_codes:
            ref_codes.append(code)

        end = pd.Timestamp.now().strftime("%Y%m%d")
        start = (pd.Timestamp.now() - pd.Timedelta(days=120)).strftime("%Y%m%d")
        loader = DataLoader(start_date=start, end_date=end, source="tx")
        try:
            raw = loader.run(stock_list=ref_codes, save_csv=False)
        except Exception as e:
            return {"error": f"数据下载失败: {str(e)[:100]}", "code": code}

        # 特征工程（跳过标签生成）
        # 推理必须保留训练模型需要的 schema；短窗口实时数据里 EMA50
        # 等长周期字段缺失率可能偏高，不能按训练清洗阈值直接丢列。
        engine = FeatureEngine(forward_period=5, drop_threshold=1.0)
        raw = engine.add_context_features(raw)
        df = engine.handle_missing(raw)
        df = engine.handle_outliers(df)
        latest = df[df["date"] == df["date"].max()].copy()
        latest = engine.standardize(latest)
        latest = self._align_model_frame(latest)

        # 预测
        scores = self.ml.predict(latest)
        probas = self.ml.predict_proba(latest) if self.ml.best_clf else None
        prob_up = probas if probas is not None else [0.5] * len(latest)

        r = pd.DataFrame({
            "code": latest["code"].values,
            "close": latest["close"].values,
            "score": scores,
            "prob_up": np.clip(prob_up, 0, 1),
        })
        r = r.sort_values("score", ascending=False).reset_index(drop=True)
        r["rank"] = range(1, len(r) + 1)
        r["pct"] = r["rank"] / len(r)

        t = r[r["code"] == code]
        if t.empty:
            return {"error": f"无法获取 {code} 数据", "code": code}

        row = t.iloc[0]
        sm, ss = r["score"].mean(), r["score"].std()
        pct = row["pct"]
        prob = row["prob_up"]
        score_z = (row["score"] - sm) / ss if ss > 0 else 0

        if prob >= self.min_signal_proba and pct <= 0.20:
            sig, sd = "[BUY++] Strong Candidate", "High confidence + top candidate rank"
        elif prob >= max(0.52, self.min_signal_proba - 0.05) and pct <= 0.35:
            sig, sd = "[BUY] Watch", "Candidate pool positive"
        elif prob < 0.45 and pct >= 0.75:
            sig, sd = "[SELL++] Sell", "Low prob + bottom rank"
        elif prob < 0.5 and pct >= 0.6:
            sig, sd = "[SELL] Reduce", "Weak outlook"
        else:
            sig, sd = "[HOLD] Hold", "Neutral"

        peers = r[r["code"] != code].copy()
        peers["score_diff"] = (peers["score"] - row["score"]).abs()

        # 截断极端预测值（小盘妖股可能导致模型过激）
        capped_score = np.clip(row["score"], -0.15, 0.15)

        return {
            "code": code, "date": str(latest["date"].iloc[0].date()),
            "close": row["close"], "score": capped_score, "score_z": score_z,
            "prob_up": prob, "rank": int(row["rank"]),
            "total_stocks": len(r), "percentile": pct,
            "signal": sig, "signal_desc": sd,
            "top10": r.head(10)[["code", "score", "prob_up"]].to_dict("records"),
            "peers": peers.nsmallest(5, "score_diff")[["code", "score", "prob_up"]].to_dict("records"),
        }

    def predict_batch(self, stock_codes: list) -> pd.DataFrame:
        """批量查询，返回 DataFrame。"""
        results = [self.predict(c) for c in stock_codes]
        valid = [r for r in results if "error" not in r]
        if not valid:
            return pd.DataFrame()
        return pd.DataFrame(valid).sort_values("rank")

    def scan(self, top_n: int = 20) -> pd.DataFrame:
        """扫描全市场 Top-N 买入标的。"""
        top = self.scores_df.head(top_n).copy()
        top["score_z"] = (top["score"] - self.score_mean) / self.score_std
        return top

    def scan_bottom(self, bottom_n: int = 20) -> pd.DataFrame:
        """扫描全市场 Bottom-N 卖出标的。"""
        bot = self.scores_df.tail(bottom_n).copy()
        bot["score_z"] = (bot["score"] - self.score_mean) / self.score_std
        return bot.sort_values("score")

    # ================================================================
    # 实时预测（无标签，直接推理最新截面）
    # ================================================================
    def predict_realtime(self, stock_code: str, lookback_days: int = 120) -> dict:
        """
        实时预测——不依赖标签，直接下载最新数据、计算因子、标准化、推理。
        可以预测到昨天/今天的数据。
        """
        import os as _os
        _os.environ.setdefault('NO_PROXY', '*')
        from src.data_loader import DataLoader
        from src.feature_engine import FeatureEngine

        code = str(stock_code).strip().zfill(6)
        print(f"[INFO] 实时预测 {code}，下载最近 {lookback_days} 天数据...")

        # Step 1: 下载 CSI300 + 目标股票
        end_date = pd.Timestamp.now().strftime("%Y%m%d")
        start_date = (pd.Timestamp.now() - pd.Timedelta(days=lookback_days + 60)).strftime("%Y%m%d")

        loader = DataLoader(start_date=start_date, end_date=end_date, source="tx")
        constituents = loader.get_csi300_constituents()
        codes = constituents["code"].tolist()
        if code not in codes:
            codes.append(code)

        raw = loader.run(stock_list=codes, save_csv=False)

        # Step 2: 特征工程的前三步（缺失→极值），跳过标签
        # 推理必须保留训练模型需要的 schema；短窗口实时数据里 EMA50
        # 等长周期字段缺失率可能偏高，不能按训练清洗阈值直接丢列。
        engine = FeatureEngine(forward_period=5, drop_threshold=1.0)
        raw = engine.add_context_features(raw)
        df = engine.handle_missing(raw)
        df = engine.handle_outliers(df)

        # 最新一天截面标准化
        latest_date = df["date"].max()
        latest = df[df["date"] == latest_date].copy()
        latest = engine.standardize(latest)
        latest = self._align_model_frame(latest)

        # Step 3: 预测
        scores = self.ml.predict(latest)
        probas = self.ml.predict_proba(latest) if self.ml.best_clf else None
        prob_up = probas if probas is not None else [0.5] * len(latest)

        results = pd.DataFrame({
            "code": latest["code"].values,
            "close": latest["close"].values,
            "score": scores,
            "prob_up": np.clip(prob_up, 0, 1),
        })
        results = results.sort_values("score", ascending=False).reset_index(drop=True)
        results["rank"] = range(1, len(results) + 1)
        results["pct"] = results["rank"] / len(results)

        # Step 4: 查找目标
        match = results[results["code"] == code]
        if match.empty:
            return {"error": f"股票 {code} 不在数据中", "code": code}

        row = match.iloc[0]
        sm, ss = results["score"].mean(), results["score"].std()
        score_z = (row["score"] - sm) / ss if ss > 0 else 0
        pct = row["pct"]
        prob = row["prob_up"]

        if prob >= self.min_signal_proba and pct <= 0.20:
            signal, signal_desc = "[BUY++] Strong Candidate", "High confidence + top candidate rank"
        elif prob >= max(0.52, self.min_signal_proba - 0.05) and pct <= 0.35:
            signal, signal_desc = "[BUY] Watch", "Candidate pool positive"
        elif prob < 0.45 and pct >= 0.75:
            signal, signal_desc = "[SELL++] Sell", "Low prob + bottom rank"
        elif prob < 0.5 and pct >= 0.60:
            signal, signal_desc = "[SELL] Reduce", "Weak outlook"
        else:
            signal, signal_desc = "[HOLD] Hold", "Neutral"

        print(f"[INFO] 实时预测完成: {latest_date.date()}, rank={int(row['rank'])}/{len(results)}")

        return {
            "code": code,
            "date": str(latest_date.date()),
            "close": row["close"],
            "score": row["score"],
            "score_z": score_z,
            "prob_up": prob,
            "rank": int(row["rank"]),
            "total_stocks": len(results),
            "percentile": pct,
            "signal": signal,
            "signal_desc": signal_desc,
            "top5": results.head(5)[["code", "score", "prob_up"]].to_dict("records"),
        }


def print_prediction(result: dict):
    """格式化打印预测报告。"""
    if "error" in result:
        print(f"\n[ERROR] {result['error']}\n")
        return

    print()
    print("=" * 60)
    print(f"  Stock Prediction Report")
    print("=" * 60)
    print(f"  Code      : {result['code']}")
    print(f"  Date      : {result['date']}")
    print(f"  Price     : {result['close']:.2f}")
    print()
    print(f"  Model Score     : {result['score']:+.4f}  "
          f"(Z-score: {result['score_z']:+.2f})")
    print(f"  Strong Prob     : {result.get('prob_up', 0.5):.1%}")
    print(f"  Rank            : {result['rank']} / {result['total_stocks']}  "
          f"(top {result['percentile']:.1%})")
    print()
    print(f"  Signal    : {result['signal']}  --  {result['signal_desc']}")
    print()
    print(f"  Market Top 10 (score | prob_up):")
    for s in result["top10"]:
        marker = " <-- queried" if s["code"] == result["code"] else ""
        p = s.get("prob_up", 0)
        print(f"     {s['code']}  {s['score']:+.4f}  {p:.1%}{marker}")
    print()
    print(f"  Nearest 5 peers by score:")
    for p in result.get("peers", []):
        pu = p.get("prob_up", 0)
        print(f"     {p['code']}  score={p['score']:+.4f}  prob={pu:.1%}")
    print()


# ================================================================
# 测试
# ================================================================
if __name__ == "__main__":
    predictor = StockPredictor()

    # 测试 1: 单只股票
    print_prediction(predictor.predict("000001"))

    # 测试 2: 批量查询
    print("\n" + "=" * 60)
    print("  Watchlist Batch Query")
    print("=" * 60)
    watchlist = ["000001", "600519", "000858", "601318", "600036"]
    batch = predictor.predict_batch(watchlist)
    print(batch[["code", "score", "rank", "percentile", "signal"]].to_string())

    # 测试 3: Top-N 扫描
    print("\n" + "=" * 60)
    print("  Market Top-10 Buy Candidates")
    print("=" * 60)
    print(predictor.scan(10)[["code", "score", "score_z", "percentile"]].to_string())
