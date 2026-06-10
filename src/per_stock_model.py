# -*- coding: utf-8 -*-
"""
单股专项日线模型
================
为监控池里的个股单独下载历史日线、训练并保存模型。

用途：
- 日常查询时优先使用该股自己的历史模式
- 作为 T+0/飞书监控的上层过滤器
"""

import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from config.settings import OUTPUT_MODELS_DIR
from src.stock_backtest import (
    add_sentiment,
    compute_factors,
    download_history,
    rolling_standardize,
)


PER_STOCK_DIR = os.path.join(OUTPUT_MODELS_DIR, "per_stock")


def _model_path(code: str) -> str:
    return os.path.join(PER_STOCK_DIR, f"{str(code).zfill(6)}_daily.pkl")


def _meta_path(code: str) -> str:
    return os.path.join(PER_STOCK_DIR, f"{str(code).zfill(6)}_daily.meta.json")


def _feature_cols(df: pd.DataFrame) -> list[str]:
    return [
        c for c in df.columns
        if c not in (
            "date", "close", "label", "label_clf", "future_ret",
            "ema12", "ema26", "ema50",
            "open_raw", "high_raw", "low_raw",
        )
    ]


class PerStockDailyModel:
    """单股日线专项模型。"""

    def __init__(self, code: str):
        self.code = str(code).zfill(6)
        self.model = None
        self.clf = None
        self.feature_cols = []
        self.metadata = {}

    @property
    def exists(self) -> bool:
        return os.path.exists(_model_path(self.code))

    @property
    def is_usable(self) -> bool:
        """专项模型质量门槛，避免弱模型覆盖全市场模型。"""
        s = self.metadata.get("cv_summary", {})
        acc = float(s.get("direction_accuracy") or 0)
        ic = float(s.get("rank_ic") or 0)
        auc = s.get("auc")
        auc = float(auc) if auc is not None else 0.5
        return (acc >= 0.53 and ic > 0) or (ic >= 0.05) or (auc >= 0.56)

    def _prepare(self, days: int = 1300,
                 start_date: str = None,
                 end_date: str = None,
                 require_label: bool = True) -> pd.DataFrame:
        raw = download_history(self.code, days=days, start_date=start_date, end_date=end_date)
        df = compute_factors(raw)
        df = add_sentiment(df, self.code)
        feat_cols = _feature_cols(df)
        df = df.replace([np.inf, -np.inf], np.nan)
        if require_label:
            df = df.dropna(subset=feat_cols + ["label"]).reset_index(drop=True)
        else:
            df[feat_cols] = df[feat_cols].ffill().fillna(0.0)
        df = rolling_standardize(df, feat_cols, window=60)
        df[feat_cols] = df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        if require_label:
            df = df.dropna(subset=feat_cols + ["label"]).reset_index(drop=True)
        return df

    def train(self, days: int = 1300,
              start_date: str = None,
              end_date: str = None,
              n_splits: int = 3) -> dict:
        print(f"[单股模型] 训练 {self.code} days={days}")
        df = self._prepare(days=days, start_date=start_date, end_date=end_date, require_label=True)
        self.feature_cols = _feature_cols(df)
        if len(df) < 180:
            raise RuntimeError(f"{self.code} 可训练样本不足: {len(df)}")

        X = df[self.feature_cols].values
        y = df["label"].values
        y_clf = (y > 0).astype(int)
        dates = pd.to_datetime(df["date"])

        tscv = TimeSeriesSplit(n_splits=min(n_splits, max(2, len(df) // 120)))
        fold_rows = []
        for fold, (tr, te) in enumerate(tscv.split(X), 1):
            reg = self._new_regressor()
            reg.fit(X[tr], y[tr], verbose=False)
            pred = reg.predict(X[te])

            if len(np.unique(y_clf[tr])) > 1:
                clf = self._new_classifier(y_clf[tr])
                clf.fit(X[tr], y_clf[tr], verbose=False)
                proba = clf.predict_proba(X[te])[:, 1]
                auc = roc_auc_score(y_clf[te], proba) if len(np.unique(y_clf[te])) > 1 else np.nan
                acc = accuracy_score(y_clf[te], proba > 0.5)
            else:
                proba = np.full(len(te), y_clf[tr][0])
                auc = np.nan
                acc = accuracy_score(y_clf[te], proba > 0.5)

            ic = pd.Series(pred).corr(pd.Series(y[te]), method="spearman")
            fold_rows.append({
                "fold": fold,
                "start": str(dates.iloc[te[0]].date()),
                "end": str(dates.iloc[te[-1]].date()),
                "direction_accuracy": float(acc),
                "rank_ic": float(0.0 if pd.isna(ic) else ic),
                "auc": None if pd.isna(auc) else float(auc),
                "avg_actual": float(np.mean(y[te])),
            })

        self.model = self._new_regressor()
        self.model.fit(X, y, verbose=False)
        self.clf = self._new_classifier(y_clf)
        self.clf.fit(X, y_clf, verbose=False)

        cv = pd.DataFrame(fold_rows)
        self.metadata = {
            "code": self.code,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "train_start": str(dates.min().date()),
            "train_end": str(dates.max().date()),
            "n_samples": int(len(df)),
            "feature_cols": self.feature_cols,
            "cv": fold_rows,
            "cv_summary": {
                "direction_accuracy": float(cv["direction_accuracy"].mean()),
                "rank_ic": float(cv["rank_ic"].mean()),
                "auc": None if cv["auc"].isna().all() else float(cv["auc"].mean()),
            },
        }
        self.save()
        return self.metadata

    def predict_latest(self, days: int = 260) -> dict:
        if self.model is None:
            self.load()
        df = self._prepare(days=days, require_label=False)
        latest = df.iloc[-1].copy()
        frame = pd.DataFrame([latest])
        for col in self.feature_cols:
            if col not in frame.columns:
                frame[col] = 0.0
        X = frame[self.feature_cols].values
        score = float(self.model.predict(X)[0])
        prob = float(self.clf.predict_proba(X)[0, 1]) if self.clf is not None else 0.5
        if prob >= 0.58 and score > 0:
            signal = "[BUY++] Per-stock Strong"
            desc = "单股模型高置信偏多"
        elif prob >= 0.52 or score > 0:
            signal = "[BUY] Per-stock Watch"
            desc = "单股模型偏多"
        elif prob <= 0.42 and score < 0:
            signal = "[SELL] Per-stock Risk"
            desc = "单股模型偏弱"
        else:
            signal = "[HOLD] Hold"
            desc = "单股模型中性"
        return {
            "code": self.code,
            "date": str(pd.to_datetime(latest["date"]).date()),
            "close": float(latest["close"]),
            "score": score,
            "prob_up": prob,
            "rank": 1,
            "total_stocks": 1,
            "percentile": 1.0,
            "signal": signal,
            "signal_desc": desc,
            "model_scope": "per_stock",
            "per_stock_cv": self.metadata.get("cv_summary", {}),
        }

    def save(self):
        os.makedirs(PER_STOCK_DIR, exist_ok=True)
        joblib.dump({
            "model": self.model,
            "clf": self.clf,
            "feature_cols": self.feature_cols,
            "metadata": self.metadata,
        }, _model_path(self.code))
        with open(_meta_path(self.code), "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)
        print(f"[单股模型] 已保存: {_model_path(self.code)}")

    def load(self):
        obj = joblib.load(_model_path(self.code))
        self.model = obj["model"]
        self.clf = obj.get("clf")
        self.feature_cols = list(obj.get("feature_cols", []))
        self.metadata = obj.get("metadata", {})
        return self

    @staticmethod
    def _new_regressor():
        return xgb.XGBRegressor(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.2,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
        )

    @staticmethod
    def _new_classifier(y):
        n_pos = int(np.sum(y))
        n_neg = int(len(y) - n_pos)
        spw = n_neg / n_pos if n_pos > 0 else 1.0
        return xgb.XGBClassifier(
            objective="binary:logistic",
            n_estimators=300,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.2,
            reg_lambda=1.0,
            scale_pos_weight=spw,
            random_state=42,
            n_jobs=-1,
        )


def train_watchlist_models(watchlist_path: str = None, days: int = 1300) -> list[dict]:
    watchlist_path = watchlist_path or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "watchlist.json",
    )
    with open(watchlist_path, "r", encoding="utf-8") as f:
        codes = json.load(f)
    results = []
    for code in codes:
        m = PerStockDailyModel(code)
        results.append(m.train(days=days))
    return results


if __name__ == "__main__":
    import sys
    codes = sys.argv[1:]
    if not codes:
        train_watchlist_models()
    else:
        for c in codes:
            PerStockDailyModel(c).train()
