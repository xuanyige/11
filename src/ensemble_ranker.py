# -*- coding: utf-8 -*-
"""Offline XGBoost + StockMixer ensemble evaluation."""

from __future__ import annotations

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit

from config.settings import OUTPUT_MODELS_DIR
from src.ml_model import MLModel
from src.stock_mixer import StockMixerLiteTrainer, StockPanelBuilder


def _date_zscore(s: pd.Series) -> pd.Series:
    std = s.std(ddof=0)
    if not np.isfinite(std) or std < 1e-9:
        return s * 0.0
    return ((s - s.mean()) / std).clip(-5, 5)


def _evaluate(rows: pd.DataFrame, score_col: str, ks=(3, 5, 10)) -> dict:
    if rows.empty:
        return {}
    df = rows.copy()
    df["date"] = pd.to_datetime(df["date"])
    daily_ic = df.groupby("date").apply(
        lambda g: MLModel.compute_rank_ic(g["future_return"].values, g[score_col].values)
    ).dropna()
    out = {
        "n_rows": int(len(df)),
        "n_dates": int(df["date"].nunique()),
        "ic_mean": float(daily_ic.mean()) if len(daily_ic) else np.nan,
        "ic_std": float(daily_ic.std()) if len(daily_ic) else np.nan,
        "icir": float(daily_ic.mean() / daily_ic.std()) if len(daily_ic) and daily_ic.std() > 0 else 0.0,
        "ic_positive_ratio": float((daily_ic > 0).mean()) if len(daily_ic) else np.nan,
        "base_positive_rate": float(df["label"].mean()),
        "all_return_mean": float(df["future_return"].mean()),
    }
    for k in ks:
        per_day = []
        for _, g in df.groupby("date"):
            top = g.sort_values(score_col, ascending=False).head(k)
            if top.empty:
                continue
            per_day.append({
                "return": top["future_return"].mean(),
                "win": (top["future_return"] > 0).mean(),
                "precision": top["label"].mean(),
            })
        m = pd.DataFrame(per_day)
        out[f"top{k}_return_mean"] = float(m["return"].mean()) if not m.empty else np.nan
        out[f"top{k}_win_rate"] = float(m["win"].mean()) if not m.empty else np.nan
        out[f"precision_at_{k}"] = float(m["precision"].mean()) if not m.empty else np.nan
        out[f"top{k}_excess_return"] = out[f"top{k}_return_mean"] - out["all_return_mean"]
        out[f"precision_at_{k}_lift"] = (
            out[f"precision_at_{k}"] / out["base_positive_rate"]
            if out["base_positive_rate"] > 0 else np.nan
        )
    return out


class EnsembleRankerEvaluator:
    """Walk-forward evaluator for weighted XGBoost/StockMixer scores."""

    def __init__(
        self,
        n_splits: int = 3,
        xgb_weight: float = 0.7,
        stock_mixer_weight: float = 0.3,
        sm_epochs: int = 8,
        sm_lookback: int = 16,
        sm_hidden_size: int = 96,
        sm_market_tokens: int = 8,
        sm_rank_loss_weight: float = 0.15,
        sm_max_stocks_per_date: int = 256,
        min_stocks_per_date: int = 20,
        xgb_estimators: int = 500,
        weight_grid: list[float] | None = None,
        seed: int = 42,
    ):
        self.n_splits = n_splits
        self.xgb_weight = xgb_weight
        self.stock_mixer_weight = stock_mixer_weight
        self.sm_epochs = sm_epochs
        self.sm_lookback = sm_lookback
        self.sm_hidden_size = sm_hidden_size
        self.sm_market_tokens = sm_market_tokens
        self.sm_rank_loss_weight = sm_rank_loss_weight
        self.sm_max_stocks_per_date = sm_max_stocks_per_date
        self.min_stocks_per_date = min_stocks_per_date
        self.xgb_estimators = xgb_estimators
        self.weight_grid = weight_grid or [0.0, 0.25, 0.5, 0.7, 0.85, 1.0]
        self.seed = seed
        self.feature_cols: list[str] = []

    @staticmethod
    def _prepare_rows(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
        work = df.copy()
        work["date"] = pd.to_datetime(work["date"])
        work["code"] = work["code"].astype(str).str.zfill(6)
        if "future_return" not in work.columns:
            work["future_return"] = pd.to_numeric(work["label"], errors="coerce").fillna(0.0)
        work = work.replace([np.inf, -np.inf], np.nan)
        return work.dropna(subset=["date", "code", "label", "future_return"] + feature_cols).reset_index(drop=True)

    def _xgb_params(self, y_train: np.ndarray) -> dict:
        y_int = y_train.astype(int)
        n_pos = max(int(y_int.sum()), 1)
        n_neg = max(len(y_int) - n_pos, 1)
        return {
            "objective": "binary:logistic",
            "learning_rate": 0.05,
            "max_depth": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "min_child_weight": 3,
            "reg_alpha": 0.1,
            "reg_lambda": 0.5,
            "n_estimators": self.xgb_estimators,
            "random_state": self.seed,
            "n_jobs": -1,
            "scale_pos_weight": n_neg / n_pos,
        }

    def run(self, df: pd.DataFrame, save_path: str | None = None) -> dict:
        self.feature_cols = StockPanelBuilder.infer_feature_cols(df)
        work = self._prepare_rows(df, self.feature_cols)
        builder = StockPanelBuilder(
            lookback=self.sm_lookback,
            min_stocks_per_date=self.min_stocks_per_date,
            feature_cols=self.feature_cols,
        ).fit(work)
        usable_dates = builder.dates()
        usable_mask = work["date"].isin(usable_dates)
        work = work[usable_mask].copy()

        print("=" * 60)
        print("  XGBoost + StockMixer ensemble evaluation")
        print("=" * 60)
        print(f"[INFO] rows={len(work)}, dates={len(usable_dates)}, features={len(self.feature_cols)}")
        print(f"[INFO] weights: xgb={self.xgb_weight}, stock_mixer={self.stock_mixer_weight}")

        all_rows = []
        tscv = TimeSeriesSplit(n_splits=self.n_splits)
        for fold, (train_idx, test_idx) in enumerate(tscv.split(usable_dates)):
            train_dates = [usable_dates[i] for i in train_idx]
            test_dates = [usable_dates[i] for i in test_idx]
            train = work[work["date"].isin(train_dates)]
            test = work[work["date"].isin(test_dates)]
            print(f"\nFold {fold + 1}: train={train_dates[0].date()}~{train_dates[-1].date()}, "
                  f"test={test_dates[0].date()}~{test_dates[-1].date()}")

            xgb_model = xgb.XGBClassifier(**self._xgb_params(train["label"].values))
            xgb_model.fit(
                train[self.feature_cols].values,
                train["label"].astype(int).values,
                verbose=False,
            )
            xgb_pred = test[["date", "code", "label", "future_return"]].copy()
            xgb_pred["xgb_score"] = xgb_model.predict_proba(test[self.feature_cols].values)[:, 1]

            sm_trainer = StockMixerLiteTrainer(
                lookback=self.sm_lookback,
                hidden_size=self.sm_hidden_size,
                market_tokens=self.sm_market_tokens,
                epochs=self.sm_epochs,
                n_splits=2,
                max_stocks_per_date=self.sm_max_stocks_per_date,
                min_stocks_per_date=self.min_stocks_per_date,
                objective="rank_regression",
                rank_loss_weight=self.sm_rank_loss_weight,
                seed=self.seed + fold,
                verbose=False,
            )
            sm_trainer.builder = builder
            sm_trainer.feature_cols = self.feature_cols
            train_ds = builder.dataset(train_dates, max_stocks_per_date=self.sm_max_stocks_per_date, shuffle_stocks=True)
            test_ds = builder.dataset(test_dates, max_stocks_per_date=self.sm_max_stocks_per_date, shuffle_stocks=False)
            sm_model = sm_trainer._fit_dataset(train_ds, len(self.feature_cols))
            sm_rows = pd.DataFrame(sm_trainer._predict_dataset(sm_model, test_ds))
            sm_rows = sm_rows.rename(columns={"score": "stock_mixer_score"})
            merged = xgb_pred.merge(
                sm_rows[["date", "code", "stock_mixer_score"]],
                on=["date", "code"],
                how="inner",
            )
            merged["xgb_z"] = merged.groupby("date")["xgb_score"].transform(_date_zscore)
            merged["stock_mixer_z"] = merged.groupby("date")["stock_mixer_score"].transform(_date_zscore)
            merged["ensemble_score"] = (
                self.xgb_weight * merged["xgb_z"]
                + self.stock_mixer_weight * merged["stock_mixer_z"]
            )
            all_rows.append(merged)

            xgb_m = _evaluate(merged, "xgb_z")
            sm_m = _evaluate(merged, "stock_mixer_z")
            ens_m = _evaluate(merged, "ensemble_score")
            print(f"  XGB Top10={xgb_m['top10_return_mean']:+.2%}, P@10={xgb_m['precision_at_10']:.2%}, IC={xgb_m['ic_mean']:.4f}")
            print(f"  SM  Top10={sm_m['top10_return_mean']:+.2%}, P@10={sm_m['precision_at_10']:.2%}, IC={sm_m['ic_mean']:.4f}")
            print(f"  ENS Top10={ens_m['top10_return_mean']:+.2%}, P@10={ens_m['precision_at_10']:.2%}, IC={ens_m['ic_mean']:.4f}")

        pred_df = pd.concat(all_rows, ignore_index=True)
        result = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "n_splits": self.n_splits,
            "xgb_weight": self.xgb_weight,
            "stock_mixer_weight": self.stock_mixer_weight,
            "sm_epochs": self.sm_epochs,
            "sm_lookback": self.sm_lookback,
            "sm_rank_loss_weight": self.sm_rank_loss_weight,
            "xgb_estimators": self.xgb_estimators,
            "metrics": {
                "xgboost": _evaluate(pred_df, "xgb_z"),
                "stock_mixer": _evaluate(pred_df, "stock_mixer_z"),
                "ensemble": _evaluate(pred_df, "ensemble_score"),
            },
        }
        grid_metrics = []
        for xgb_w in self.weight_grid:
            sm_w = 1.0 - float(xgb_w)
            col = f"ensemble_grid_{xgb_w:.2f}"
            pred_df[col] = float(xgb_w) * pred_df["xgb_z"] + sm_w * pred_df["stock_mixer_z"]
            metrics = _evaluate(pred_df, col)
            metrics["xgb_weight"] = float(xgb_w)
            metrics["stock_mixer_weight"] = sm_w
            grid_metrics.append(metrics)
        result["weight_grid"] = grid_metrics
        if grid_metrics:
            result["best_by_top10_excess"] = max(
                grid_metrics,
                key=lambda m: -np.inf if not np.isfinite(m.get("top10_excess_return", np.nan)) else m["top10_excess_return"],
            )
            result["best_by_precision_at_10"] = max(
                grid_metrics,
                key=lambda m: -np.inf if not np.isfinite(m.get("precision_at_10", np.nan)) else m["precision_at_10"],
            )
        save_path = save_path or os.path.join(OUTPUT_MODELS_DIR, "ensemble_ranker_eval.json")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        print("\n" + "=" * 60)
        print("  Ensemble evaluation done")
        print("=" * 60)
        for name, metrics in result["metrics"].items():
            print(f"  {name:12s} IC={metrics['ic_mean']:.4f}, "
                  f"Top10={metrics['top10_return_mean']:+.2%}, "
                  f"Excess={metrics['top10_excess_return']:+.2%}, "
                  f"P@10={metrics['precision_at_10']:.2%}")
        best = result.get("best_by_top10_excess")
        if best:
            print(f"  best grid    xgb={best['xgb_weight']:.2f}, sm={best['stock_mixer_weight']:.2f}, "
                  f"Top10={best['top10_return_mean']:+.2%}, "
                  f"Excess={best['top10_excess_return']:+.2%}, "
                  f"P@10={best['precision_at_10']:.2%}")
        print(f"  Saved: {save_path}")
        return result
