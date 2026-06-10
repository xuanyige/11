# -*- coding: utf-8 -*-
"""
StockMixer-lite daily cross-sectional ranker.

This is a pragmatic implementation inspired by "StockMixer: A Simple Yet
Strong MLP-Based Architecture for Stock Price Forecasting" (AAAI 2024).
It keeps the important ideas for this project:

- indicator mixing: feature interactions at each day
- multi-scale time mixing: recent windows pooled at several scales
- stock/market mixing: stock -> market tokens -> stock influence

The model is intentionally isolated from the live predictor.  Use it as an
offline challenger against the existing XGBoost ranker before wiring it into
production signals.
"""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover - covered by runtime guard
    torch = None
    nn = None
    F = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

from config.settings import DATA_PROCESSED_DIR, OUTPUT_MODELS_DIR
from src.ml_model import MLModel


@dataclass
class SequenceRef:
    date: pd.Timestamp
    code: str
    group_id: int
    end_pos: int


class StockPanelDataset:
    """Date-grouped stock sequences for cross-sectional training."""

    def __init__(
        self,
        groups: list[list[SequenceRef]],
        arrays: list[np.ndarray],
        labels: list[np.ndarray],
        returns: list[np.ndarray],
        lookback: int,
        max_stocks_per_date: int = 256,
        shuffle_stocks: bool = True,
    ):
        self.groups = groups
        self.arrays = arrays
        self.labels = labels
        self.returns = returns
        self.lookback = lookback
        self.max_stocks_per_date = max_stocks_per_date
        self.shuffle_stocks = shuffle_stocks

    def __len__(self) -> int:
        return len(self.groups)

    def iter_days(self, shuffle_days: bool = False) -> Iterable[tuple[pd.Timestamp, list[str], torch.Tensor, torch.Tensor, torch.Tensor]]:
        order = list(range(len(self.groups)))
        if shuffle_days:
            random.shuffle(order)
        for idx in order:
            refs = list(self.groups[idx])
            if self.shuffle_stocks and len(refs) > self.max_stocks_per_date:
                refs = random.sample(refs, self.max_stocks_per_date)
            elif len(refs) > self.max_stocks_per_date:
                refs = refs[:self.max_stocks_per_date]

            xs, ys, rets, codes = [], [], [], []
            for ref in refs:
                start = ref.end_pos - self.lookback + 1
                xs.append(self.arrays[ref.group_id][start:ref.end_pos + 1])
                ys.append(self.labels[ref.group_id][ref.end_pos])
                rets.append(self.returns[ref.group_id][ref.end_pos])
                codes.append(ref.code)

            x = torch.tensor(np.stack(xs), dtype=torch.float32)
            y = torch.tensor(np.asarray(ys), dtype=torch.float32)
            ret = torch.tensor(np.asarray(rets), dtype=torch.float32)
            yield refs[0].date, codes, x, y, ret


class StockPanelBuilder:
    """Build reusable panel references without materializing every sequence."""

    def __init__(
        self,
        lookback: int = 16,
        min_stocks_per_date: int = 20,
        feature_cols: list[str] | None = None,
    ):
        self.lookback = lookback
        self.min_stocks_per_date = min_stocks_per_date
        self.feature_cols = feature_cols
        self.arrays: list[np.ndarray] = []
        self.labels: list[np.ndarray] = []
        self.returns: list[np.ndarray] = []
        self.refs_by_date: dict[pd.Timestamp, list[SequenceRef]] = {}

    @staticmethod
    def infer_feature_cols(df: pd.DataFrame) -> list[str]:
        meta_cols = MLModel._meta_cols(df)
        cols = []
        for col in df.columns:
            if col in meta_cols:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                cols.append(col)
        return cols

    def fit(self, df: pd.DataFrame) -> "StockPanelBuilder":
        work = df.copy()
        work["date"] = pd.to_datetime(work["date"])
        work["code"] = work["code"].astype(str).str.zfill(6)
        self.feature_cols = self.feature_cols or self.infer_feature_cols(work)

        required = ["date", "code", "label"] + self.feature_cols
        if "future_return" in work.columns:
            required.append("future_return")
        missing = [c for c in required if c not in work.columns]
        if missing:
            raise ValueError(f"missing required columns: {missing}")

        work = work.replace([np.inf, -np.inf], np.nan)
        work = work.dropna(subset=["date", "code", "label"] + self.feature_cols)
        if "future_return" not in work.columns:
            work["future_return"] = pd.to_numeric(work["label"], errors="coerce").fillna(0.0)
        else:
            work["future_return"] = pd.to_numeric(work["future_return"], errors="coerce").fillna(0.0)

        self.arrays.clear()
        self.labels.clear()
        self.returns.clear()
        self.refs_by_date.clear()

        for code, g in work.sort_values(["code", "date"]).groupby("code", sort=False):
            if len(g) < self.lookback:
                continue
            arr = g[self.feature_cols].astype("float32").to_numpy()
            y = pd.to_numeric(g["label"], errors="coerce").astype("float32").to_numpy()
            ret = g["future_return"].astype("float32").to_numpy()
            dates = g["date"].to_numpy()

            group_id = len(self.arrays)
            self.arrays.append(arr)
            self.labels.append(y)
            self.returns.append(ret)

            for pos in range(self.lookback - 1, len(g)):
                if not np.isfinite(y[pos]):
                    continue
                date = pd.Timestamp(dates[pos])
                self.refs_by_date.setdefault(date, []).append(
                    SequenceRef(date=date, code=code, group_id=group_id, end_pos=pos)
                )

        self.refs_by_date = {
            d: refs for d, refs in self.refs_by_date.items()
            if len(refs) >= self.min_stocks_per_date
        }
        if not self.refs_by_date:
            raise ValueError("no usable date groups; lower lookback/min_stocks_per_date or check data")
        return self

    def dates(self) -> list[pd.Timestamp]:
        return sorted(self.refs_by_date)

    def dataset(
        self,
        dates: Iterable[pd.Timestamp],
        max_stocks_per_date: int = 256,
        shuffle_stocks: bool = True,
    ) -> StockPanelDataset:
        groups = [self.refs_by_date[pd.Timestamp(d)] for d in dates if pd.Timestamp(d) in self.refs_by_date]
        return StockPanelDataset(
            groups=groups,
            arrays=self.arrays,
            labels=self.labels,
            returns=self.returns,
            lookback=self.lookback,
            max_stocks_per_date=max_stocks_per_date,
            shuffle_stocks=shuffle_stocks,
        )


class IndicatorMixer(nn.Module):
    def __init__(self, n_features: int, expansion: int = 2, dropout: float = 0.1):
        super().__init__()
        hidden = max(16, n_features * expansion)
        self.norm = nn.LayerNorm(n_features)
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(self.norm(x))


class MultiScaleTimeMixer(nn.Module):
    def __init__(
        self,
        n_features: int,
        hidden_size: int = 96,
        lookback: int = 16,
        patch_sizes: tuple[int, ...] = (1, 2, 4),
        dropout: float = 0.1,
    ):
        super().__init__()
        self.lookback = lookback
        self.patch_sizes = tuple(k for k in patch_sizes if k >= 1 and lookback // k >= 1)
        self.indicator_mixers = nn.ModuleList([
            IndicatorMixer(n_features, dropout=dropout) for _ in self.patch_sizes
        ])
        self.proj = nn.Linear(n_features, hidden_size)
        in_dim = sum((lookback // k) * hidden_size for k in self.patch_sizes)
        self.out = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def _pool(self, x: torch.Tensor, k: int) -> torch.Tensor:
        if k == 1:
            return x
        n, t, f = x.shape
        usable = (t // k) * k
        pooled = x[:, t - usable:, :].reshape(n, usable // k, k, f).mean(dim=2)
        return pooled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pieces = []
        for k, mixer in zip(self.patch_sizes, self.indicator_mixers):
            pooled = self._pool(x, k)
            mixed = mixer(pooled)
            emb = self.proj(mixed).flatten(start_dim=1)
            pieces.append(emb)
        return self.out(torch.cat(pieces, dim=1))


class MarketStockMixer(nn.Module):
    """Dynamic stock -> market-token -> stock mixing."""

    def __init__(self, hidden_size: int = 96, market_tokens: int = 8, dropout: float = 0.1):
        super().__init__()
        self.market_tokens = market_tokens
        self.norm = nn.LayerNorm(hidden_size)
        self.stock_to_market = nn.Linear(hidden_size, market_tokens)
        self.market_to_stock = nn.Linear(hidden_size, market_tokens)
        self.fuse = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        base = self.norm(h)
        s2m = torch.softmax(self.stock_to_market(base).transpose(0, 1), dim=1)
        market = s2m @ base
        m2s = torch.softmax(self.market_to_stock(base), dim=1)
        context = m2s @ market
        return h + self.fuse(torch.cat([h, context], dim=1))


class StockMixerLiteNet(nn.Module):
    def __init__(
        self,
        n_features: int,
        lookback: int = 16,
        hidden_size: int = 96,
        patch_sizes: tuple[int, ...] = (1, 2, 4),
        market_tokens: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.time_mixer = MultiScaleTimeMixer(
            n_features=n_features,
            hidden_size=hidden_size,
            lookback=lookback,
            patch_sizes=patch_sizes,
            dropout=dropout,
        )
        self.stock_mixer = MarketStockMixer(hidden_size, market_tokens, dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        own = self.time_mixer(x)
        mixed = self.stock_mixer(own)
        return self.head(torch.cat([own, mixed], dim=1)).squeeze(-1)


class StockMixerLiteTrainer:
    def __init__(
        self,
        lookback: int = 16,
        hidden_size: int = 96,
        patch_sizes: tuple[int, ...] = (1, 2, 4),
        market_tokens: int = 8,
        dropout: float = 0.1,
        lr: float = 1e-3,
        epochs: int = 8,
        n_splits: int = 3,
        max_stocks_per_date: int = 256,
        min_stocks_per_date: int = 20,
        objective: str = "rank_regression",
        rank_loss_weight: float = 0.15,
        max_rank_pairs: int = 4096,
        device: str | None = None,
        seed: int = 42,
        verbose: bool = True,
    ):
        if torch is None:
            raise ImportError("torch is required for StockMixer-lite") from _TORCH_IMPORT_ERROR
        self.lookback = lookback
        self.hidden_size = hidden_size
        self.patch_sizes = patch_sizes
        self.market_tokens = market_tokens
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.n_splits = n_splits
        self.max_stocks_per_date = max_stocks_per_date
        self.min_stocks_per_date = min_stocks_per_date
        self.objective = objective
        self.rank_loss_weight = rank_loss_weight
        self.max_rank_pairs = max_rank_pairs
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.seed = seed
        self.verbose = verbose

        self.builder: StockPanelBuilder | None = None
        self.feature_cols: list[str] = []
        self.model: StockMixerLiteNet | None = None
        self.cv_results: list[dict] = []
        self.metadata: dict = {}

        if self.objective not in ("rank_regression", "classification"):
            raise ValueError("objective must be 'rank_regression' or 'classification'")

    def _set_seed(self):
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _new_model(self, n_features: int) -> StockMixerLiteNet:
        return StockMixerLiteNet(
            n_features=n_features,
            lookback=self.lookback,
            hidden_size=self.hidden_size,
            patch_sizes=self.patch_sizes,
            market_tokens=self.market_tokens,
            dropout=self.dropout,
        ).to(self.device)

    @staticmethod
    def _binary_pos_weight(dataset: StockPanelDataset) -> torch.Tensor:
        pos = 0
        total = 0
        for _, _, _, y, _ in dataset.iter_days(shuffle_days=False):
            pos += int((y > 0).sum().item())
            total += len(y)
        neg = max(total - pos, 1)
        pos = max(pos, 1)
        return torch.tensor(neg / pos, dtype=torch.float32)

    def _rank_loss(self, pred: torch.Tensor, ret: torch.Tensor) -> torch.Tensor:
        n = len(pred)
        if n < 3 or self.rank_loss_weight <= 0:
            return pred.new_tensor(0.0)
        max_pairs = min(self.max_rank_pairs, n * (n - 1) // 2)
        i = torch.randint(0, n, (max_pairs,), device=pred.device)
        j = torch.randint(0, n, (max_pairs,), device=pred.device)
        keep = i != j
        if not keep.any():
            return pred.new_tensor(0.0)
        i, j = i[keep], j[keep]
        direction = torch.sign(ret[i] - ret[j])
        useful = direction != 0
        if not useful.any():
            return pred.new_tensor(0.0)
        margin = (pred[i] - pred[j]) * direction
        return F.relu(0.02 - margin[useful]).mean()

    @staticmethod
    def _daily_return_target(ret: torch.Tensor) -> torch.Tensor:
        """Cross-sectional z-score return target for pointwise regression."""
        std = ret.std(unbiased=False)
        if float(std.detach().cpu()) < 1e-6:
            return ret * 0.0
        return ((ret - ret.mean()) / std).clamp(-5.0, 5.0)

    def _fit_dataset(self, train_ds: StockPanelDataset, n_features: int) -> StockMixerLiteNet:
        model = self._new_model(n_features)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
        if self.objective == "classification":
            pos_weight = self._binary_pos_weight(train_ds).to(self.device)
            bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            huber = nn.SmoothL1Loss(beta=0.5)

        for epoch in range(self.epochs):
            model.train()
            losses = []
            for _, _, x, y, ret in train_ds.iter_days(shuffle_days=True):
                x = x.to(self.device)
                y = (y > 0).float().to(self.device)
                ret = ret.to(self.device)
                pred = model(x)
                if self.objective == "classification":
                    point_loss = bce(pred, y)
                else:
                    point_loss = huber(pred, self._daily_return_target(ret))
                loss = point_loss + self.rank_loss_weight * self._rank_loss(pred, ret)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            if self.verbose:
                print(f"    epoch {epoch + 1:02d}/{self.epochs}, loss={np.mean(losses):.5f}")
        return model

    @staticmethod
    def _evaluate_predictions(rows: list[dict], ks=(3, 5, 10)) -> dict:
        df = pd.DataFrame(rows)
        if df.empty:
            return {}
        daily_ic = df.groupby("date").apply(
            lambda g: spearmanr(g["future_return"].values, g["score"].values)[0]
            if len(g) >= 5 else np.nan
        ).dropna()
        y_true = df["label"].astype(int).values
        score = df["score"].values
        pred = (df["prob"].values >= 0.5).astype(int)
        out = {
            "n_rows": int(len(df)),
            "n_dates": int(df["date"].nunique()),
            "ic_mean": float(daily_ic.mean()) if len(daily_ic) else np.nan,
            "ic_std": float(daily_ic.std()) if len(daily_ic) else np.nan,
            "icir": float(daily_ic.mean() / daily_ic.std()) if len(daily_ic) and daily_ic.std() > 0 else 0.0,
            "ic_positive_ratio": float((daily_ic > 0).mean()) if len(daily_ic) else np.nan,
            "clf_accuracy": float(accuracy_score(y_true, pred)) if len(np.unique(y_true)) > 1 else np.nan,
            "clf_auc": float(roc_auc_score(y_true, score)) if len(np.unique(y_true)) > 1 else np.nan,
            "base_positive_rate": float(df["label"].mean()),
            "all_return_mean": float(df["future_return"].mean()),
        }
        for k in ks:
            per_day = []
            for _, g in df.groupby("date"):
                top = g.sort_values("score", ascending=False).head(k)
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

    def _predict_dataset(self, model: StockMixerLiteNet, ds: StockPanelDataset) -> list[dict]:
        model.eval()
        rows = []
        with torch.no_grad():
            for date, codes, x, y, ret in ds.iter_days(shuffle_days=False):
                logits = model(x.to(self.device)).detach().cpu()
                prob = torch.sigmoid(logits).numpy()
                for code, yi, ri, si, pi in zip(codes, y.numpy(), ret.numpy(), logits.numpy(), prob):
                    rows.append({
                        "date": pd.Timestamp(date),
                        "code": code,
                        "label": int(yi > 0),
                        "future_return": float(ri),
                        "score": float(si),
                        "prob": float(pi),
                    })
        return rows

    def train(self, df: pd.DataFrame, save_path: str | None = None) -> dict:
        self._set_seed()
        print("=" * 60)
        print("  StockMixer-lite daily ranker")
        print("=" * 60)

        self.builder = StockPanelBuilder(
            lookback=self.lookback,
            min_stocks_per_date=self.min_stocks_per_date,
        ).fit(df)
        self.feature_cols = list(self.builder.feature_cols or [])
        dates = self.builder.dates()
        n_features = len(self.feature_cols)

        print(f"[INFO] dates={len(dates)}, features={n_features}, lookback={self.lookback}, device={self.device}")
        print(f"[INFO] objective={self.objective}, rank_loss_weight={self.rank_loss_weight}")
        print(f"[INFO] feature sample: {self.feature_cols[:12]}")

        tscv = TimeSeriesSplit(n_splits=self.n_splits)
        self.cv_results = []
        for fold, (train_idx, test_idx) in enumerate(tscv.split(dates)):
            train_dates = [dates[i] for i in train_idx]
            test_dates = [dates[i] for i in test_idx]
            print(f"\nFold {fold + 1}: train={train_dates[0].date()}~{train_dates[-1].date()}, "
                  f"test={test_dates[0].date()}~{test_dates[-1].date()}")
            train_ds = self.builder.dataset(
                train_dates,
                max_stocks_per_date=self.max_stocks_per_date,
                shuffle_stocks=True,
            )
            test_ds = self.builder.dataset(
                test_dates,
                max_stocks_per_date=self.max_stocks_per_date,
                shuffle_stocks=False,
            )
            model = self._fit_dataset(train_ds, n_features)
            rows = self._predict_dataset(model, test_ds)
            metrics = self._evaluate_predictions(rows)
            metrics["fold"] = fold + 1
            self.cv_results.append(metrics)
            print(f"  IC={metrics['ic_mean']:.4f}, ICIR={metrics['icir']:.2f}, "
                  f"AUC={metrics['clf_auc']:.4f}, Top10Ret={metrics['top10_return_mean']:+.2%}, "
                  f"P@10={metrics['precision_at_10']:.2%} "
                  f"(lift {metrics['precision_at_10_lift']:.2f}x)")

        summary = self._summarize()

        print("\n[INFO] fitting final model on full panel...")
        full_ds = self.builder.dataset(
            dates,
            max_stocks_per_date=self.max_stocks_per_date,
            shuffle_stocks=True,
        )
        self.model = self._fit_dataset(full_ds, n_features)

        self.metadata = {
            "artifact_version": 1,
            "model_type": "stock_mixer_lite",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "lookback": self.lookback,
            "hidden_size": self.hidden_size,
            "patch_sizes": list(self.patch_sizes),
            "market_tokens": self.market_tokens,
            "dropout": self.dropout,
            "epochs": self.epochs,
            "n_splits": self.n_splits,
            "max_stocks_per_date": self.max_stocks_per_date,
            "min_stocks_per_date": self.min_stocks_per_date,
            "objective": self.objective,
            "rank_loss_weight": self.rank_loss_weight,
            "feature_cols": self.feature_cols,
            "cv_summary": summary,
        }

        save_path = save_path or os.path.join(OUTPUT_MODELS_DIR, "stock_mixer_lite.pt")
        self.save(save_path)

        print("\n" + "=" * 60)
        print("  StockMixer-lite done")
        print("=" * 60)
        print(f"  CV Rank IC mean : {summary['ic_mean_avg']:.4f}")
        print(f"  CV ICIR         : {summary['icir_avg']:.2f}")
        print(f"  CV CLF AUC      : {summary['clf_auc_avg']:.4f}")
        print(f"  CV Base HitRate : {summary['base_positive_rate_avg']:.2%}")
        print(f"  CV All Return   : {summary['all_return_mean_avg']:+.2%}")
        print(f"  CV Top10 Return : {summary['top10_return_mean_avg']:+.2%} "
              f"(excess {summary['top10_excess_return_avg']:+.2%})")
        print(f"  CV Precision@10 : {summary['precision_at_10_avg']:.2%} "
              f"(lift {summary['precision_at_10_lift']:.2f}x)")
        print(f"  Model saved     : {save_path}")
        return summary

    def _summarize(self) -> dict:
        df = pd.DataFrame(self.cv_results)
        summary = {}
        for col in df.columns:
            if col == "fold":
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                summary[f"{col}_avg"] = float(df[col].mean())
        for k in (3, 5, 10):
            p = summary.get(f"precision_at_{k}_avg", np.nan)
            r = summary.get(f"top{k}_return_mean_avg", np.nan)
            base_p = summary.get("base_positive_rate_avg", np.nan)
            base_r = summary.get("all_return_mean_avg", np.nan)
            summary[f"precision_at_{k}_lift"] = p / base_p if base_p and not math.isnan(p) else np.nan
            summary[f"top{k}_excess_return_avg"] = r - base_r if not math.isnan(r) and not math.isnan(base_r) else np.nan
        return summary

    def save(self, path: str):
        if self.model is None:
            raise ValueError("model is not trained")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "state_dict": self.model.state_dict(),
            "metadata": self.metadata,
        }, path)
        meta_path = os.path.splitext(path)[0] + ".json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)
        cols_path = os.path.splitext(path)[0] + "_features.pkl"
        joblib.dump(self.feature_cols, cols_path)

    @classmethod
    def load(cls, path: str, device: str | None = None) -> "StockMixerLiteTrainer":
        if torch is None:
            raise ImportError("torch is required for StockMixer-lite") from _TORCH_IMPORT_ERROR
        ckpt = torch.load(path, map_location=device or "cpu")
        meta = ckpt["metadata"]
        trainer = cls(
            lookback=int(meta["lookback"]),
            hidden_size=int(meta["hidden_size"]),
            patch_sizes=tuple(meta["patch_sizes"]),
            market_tokens=int(meta["market_tokens"]),
            dropout=float(meta["dropout"]),
            epochs=int(meta.get("epochs", 1)),
            n_splits=int(meta.get("n_splits", 3)),
            max_stocks_per_date=int(meta.get("max_stocks_per_date", 256)),
            min_stocks_per_date=int(meta.get("min_stocks_per_date", 20)),
            objective=meta.get("objective", "rank_regression"),
            rank_loss_weight=float(meta.get("rank_loss_weight", 0.15)),
            device=device,
        )
        trainer.feature_cols = list(meta["feature_cols"])
        trainer.model = trainer._new_model(len(trainer.feature_cols))
        trainer.model.load_state_dict(ckpt["state_dict"])
        trainer.model.eval()
        trainer.metadata = meta
        return trainer


def load_processed(path: str | None = None) -> pd.DataFrame:
    path = path or os.path.join(DATA_PROCESSED_DIR, "features_labeled.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"processed data not found: {path}")
    return pd.read_csv(path, dtype={"code": str})
