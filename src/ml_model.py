"""
机器学习训练模块
=================
- 时间序列交叉验证（TimeSeriesSplit）防未来数据泄露
- 候选池内分类/三分类精排，兼容旧版回归
- Precision@K / Top-K 未来收益评估
- 时间衰减样本权重
- 特征重要性分析
"""

import os
import json
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
import xgboost as xgb
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # 非交互后端，适合服务器/脚本

from tqdm import tqdm
import joblib


class MLModel:
    """
    时间序列感知的 ML 训练器。
    输入: feature_engine 输出的 features_labeled.csv
    输出: 训练好的 XGBoost 模型 + 特征重要性 + 评估指标
    """

    def __init__(self,
                 n_splits: int = 5,
                 xgb_params: dict = None,
                 early_stopping_rounds: int = 50,
                 candidate_only: bool = True,
                 time_decay_halflife_days: int = 252,
                 min_signal_proba: float = 0.60,
                 verbose: bool = True):
        """
        n_splits: TimeSeriesSplit 的折数
        xgb_params: XGBoost 参数字典，默认值适合中等规模数据
        """
        self.n_splits = n_splits
        self.early_stopping_rounds = early_stopping_rounds
        self.candidate_only = candidate_only
        self.time_decay_halflife_days = time_decay_halflife_days
        self.min_signal_proba = min_signal_proba
        self.verbose = verbose

        self.xgb_params = xgb_params or {
            "objective": "reg:squarederror",
            "learning_rate": 0.05,
            "max_depth": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "min_child_weight": 3,
            "reg_alpha": 0.1,
            "reg_lambda": 0.5,
            "n_estimators": 500,
            "random_state": 42,
            "n_jobs": -1,
        }

        # 训练后的结果
        self.models = []           # 每折训练的回归模型
        self.feature_names = []    # 因子列名
        self.cv_results = []       # 每折评估结果
        self.feature_importance_df = None  # 汇总的特征重要性
        self.best_model = None     # 最终回归模型 (预测幅度)
        self.best_clf = None       # 最终分类模型 (预测涨跌概率)
        self.metadata = {}
        self.train_start = None
        self.train_end = None
        self.target_task = "regression"
        self.n_classes = 0

    @staticmethod
    def _meta_cols(df: pd.DataFrame = None) -> set:
        base = {
            "date", "code", "name", "label", "future_return",
            "excess_return", "market_return", "close", "sector_bucket",
            "future_rank_pct", "future_max_return", "future_min_return",
        }
        if df is not None:
            base.update(c for c in df.columns if c.startswith("future_return_"))
            base.update(c for c in df.columns if c.startswith("label_"))
        return base

    # ================================================================
    # 1. 准备训练数据
    # ================================================================
    def prepare_data(self, df: pd.DataFrame):
        """
        从处理后的 DataFrame 中提取特征矩阵 X 和标签向量 y。
        自动排除元数据列和标签相关列。
        """
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])

        if self.candidate_only and "candidate_pool" in df.columns:
            before = len(df)
            candidate_mask = df["candidate_pool"].fillna(0) > 0
            use_candidate_filter = candidate_mask.any()

            # 如果候选池没有提高强势样本密度，就不要硬过滤。
            # 候选池仍保留为特征，让模型自己学习它是否有效。
            if use_candidate_filter and "label" in df.columns:
                labels = pd.to_numeric(df["label"], errors="coerce")
                positive = labels.eq(labels.max()) if labels.max() > 1 else labels.gt(0)
                full_rate = positive.mean()
                cand_rate = positive[candidate_mask].mean()
                min_rows = max(1000, int(before * 0.10))
                if cand_rate < full_rate or candidate_mask.sum() < min_rows:
                    use_candidate_filter = False
                    if self.verbose:
                        print("[WARN] 候选池未提升训练密度，自动退回全样本训练: "
                              f"full_pos={full_rate:.2%}, cand_pos={cand_rate:.2%}, "
                              f"cand_rows={candidate_mask.sum()}/{before}")

            if use_candidate_filter:
                df = df[candidate_mask].copy()
            else:
                self.candidate_only = False

            if self.verbose:
                print(f"[INFO] 候选池过滤: {len(df)}/{before} 行 "
                      f"({len(df)/before:.1%}), enabled={use_candidate_filter}")
            if df.empty:
                raise ValueError("candidate_pool 过滤后没有训练样本，请检查特征工程或关闭 candidate_only。")

        meta_cols = self._meta_cols(df)
        feature_cols = [c for c in df.columns if c not in meta_cols]

        X = df[feature_cols].values
        y = df["label"].values
        # 兜底移除 inf/nan（正常情况 feature_engine 已处理）
        valid = np.isfinite(y)
        if not valid.all():
            print(f"[WARN] 标签中 {len(y) - valid.sum()} 个无效值 (inf/nan) 被移除")
            X, y = X[valid], y[valid]
            df = df.loc[valid]
        dates = pd.to_datetime(df["date"])
        realized_return = pd.to_numeric(df.get("future_return", df["label"]), errors="coerce").fillna(0).values
        self.train_start = str(dates.min().date())
        self.train_end = str(dates.max().date())
        self.target_task, self.n_classes = self._infer_task(y)

        self.feature_names = feature_cols
        if self.verbose:
            print(f"[INFO] 特征矩阵 X: {X.shape}, 标签 y: {y.shape}")
            print(f"[INFO] 因子列表 ({len(feature_cols)}): {feature_cols}")
            print(f"[INFO] 训练目标: {self.target_task}, classes={self.n_classes or '-'}")
        return X, y, dates, realized_return

    @staticmethod
    def _infer_task(y: np.ndarray) -> tuple[str, int]:
        y_no_nan = pd.Series(y).dropna()
        unique = sorted(y_no_nan.unique().tolist())
        integer_like = all(float(v).is_integer() for v in unique)
        if integer_like and 2 <= len(unique) <= 3 and set(unique).issubset({0, 1, 2}):
            return ("multiclass" if len(unique) == 3 else "binary"), len(unique)
        return "regression", 0

    def _sample_weight(self, dates: pd.Series) -> np.ndarray:
        if not self.time_decay_halflife_days or self.time_decay_halflife_days <= 0:
            return np.ones(len(dates), dtype=float)
        max_date = pd.to_datetime(dates).max()
        age_days = (max_date - pd.to_datetime(dates)).dt.days.clip(lower=0)
        return np.power(0.5, age_days / self.time_decay_halflife_days).astype(float).values

    # ================================================================
    # 2. 按日期划分时间序列交叉验证
    # ================================================================
    def _get_date_splits(self, dates: pd.Series):
        """
        生成 TimeSeriesSplit 的 train/test 索引。
        split 按时间顺序，确保训练集全部早于测试集。
        """
        unique_dates = sorted(dates.unique())
        n_dates = len(unique_dates)

        tscv = TimeSeriesSplit(n_splits=self.n_splits)
        splits = []

        for fold, (train_dates_idx, test_dates_idx) in enumerate(
            tscv.split(unique_dates)
        ):
            train_dates = set(unique_dates[i] for i in train_dates_idx)
            test_dates = set(unique_dates[i] for i in test_dates_idx)

            train_mask = dates.isin(train_dates).values
            test_mask = dates.isin(test_dates).values

            train_min = min(train_dates)
            train_max = max(train_dates)
            test_min = min(test_dates)
            test_max = max(test_dates)

            splits.append((train_mask, test_mask))

            if self.verbose:
                print(f"  Fold {fold+1}: train={train_min.date()}~{train_max.date()} "
                      f"({train_mask.sum()} rows), "
                      f"test={test_min.date()}~{test_max.date()} "
                      f"({test_mask.sum()} rows)")

        return splits

    # ================================================================
    # 3. 计算 Rank IC（量化核心指标）
    # ================================================================
    @staticmethod
    def compute_rank_ic(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        计算截面 Rank IC = Spearman 相关系数。
        值域 [-1, 1]，越大表示预测排序与实际排序越一致。
        > 0.05 通常视为有预测能力。
        """
        if len(y_true) < 5:
            return np.nan
        ic, _ = spearmanr(y_true, y_pred)
        return ic

    # ================================================================
    # 4. 单折训练与评估
    # ================================================================
    def _train_one_fold(self, X_train, y_train, X_test, y_test,
                        dates_train, dates_test, ret_test, fold: int):
        """训练一折，返回模型和评估指标。"""
        sample_weight = self._sample_weight(dates_train)
        clf_auc = np.nan
        clf_acc = np.nan
        clf_logloss = np.nan

        if self.target_task == "regression":
            model = xgb.XGBRegressor(**self.xgb_params)
            model.fit(
                X_train, y_train,
                eval_set=[(X_test, y_test)],
                sample_weight=sample_weight,
                verbose=False,
            )
            y_pred = model.predict(X_test)
        else:
            if self.target_task == "binary":
                y_train_fit = y_train.astype(int)
                n_pos = y_train_fit.sum()
                n_neg = len(y_train_fit) - n_pos
                clf_params = self._clf_params(n_neg / n_pos if n_pos > 0 else 1)
            else:
                y_train_fit = y_train.astype(int)
                clf_params = self._multi_params()
            clf = xgb.XGBClassifier(**clf_params)
            clf.fit(X_train, y_train_fit, sample_weight=sample_weight, verbose=False)
            proba = clf.predict_proba(X_test)
            y_clf_pred = clf.predict(X_test)
            y_test_int = y_test.astype(int)
            clf_acc = accuracy_score(y_test_int, y_clf_pred)
            try:
                clf_logloss = log_loss(y_test_int, proba, labels=list(range(proba.shape[1])))
            except Exception:
                clf_logloss = np.nan
            if self.target_task == "binary":
                y_pred = proba[:, 1]
                if len(np.unique(y_test_int)) == 2:
                    clf_auc = roc_auc_score(y_test_int, y_pred)
            else:
                # 三分类精排分：强势类概率 - 弱势类概率。
                y_pred = proba[:, 2] - proba[:, 0]
                y_test_binary = (y_test_int == 2).astype(int)
                if len(np.unique(y_test_binary)) == 2:
                    clf_auc = roc_auc_score(y_test_binary, proba[:, 2])
            model = clf

        # 按日计算截面 Rank IC
        df_test = pd.DataFrame({
            "date": dates_test,
            "y_true": y_test,
            "y_pred": y_pred,
            "future_return": ret_test,
        })
        daily_ic = df_test.groupby("date").apply(
            lambda g: self.compute_rank_ic(g["future_return"].values, g["y_pred"].values)
        ).dropna()

        ic_mean = daily_ic.mean()
        ic_std = daily_ic.std()
        icir = ic_mean / ic_std if ic_std > 0 else 0.0

        mse = np.mean((ret_test - y_pred) ** 2) if self.target_task == "regression" else np.nan
        mae = np.mean(np.abs(ret_test - y_pred)) if self.target_task == "regression" else np.nan

        topk_metrics = self._topk_metrics(df_test)
        if df_test["y_true"].max() > 1:
            base_positive = df_test["y_true"].eq(df_test["y_true"].max()).mean()
        else:
            base_positive = df_test["y_true"].gt(0).mean()
        all_return_mean = df_test["future_return"].mean()

        result = {
            "fold": fold + 1,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "ic_mean": ic_mean,
            "ic_std": ic_std,
            "icir": icir,
            "ic_positive_ratio": (daily_ic > 0).mean(),
            "mse": mse,
            "mae": mae,
            "clf_accuracy": clf_acc,
            "clf_auc": clf_auc,
            "clf_logloss": clf_logloss,
            "base_positive_rate": base_positive,
            "all_return_mean": all_return_mean,
            **topk_metrics,
            "model": model,
        }

        if self.verbose:
            auc_text = f"{clf_auc:.4f}" if not np.isnan(clf_auc) else "N/A"
            print(f"  Fold {fold+1} result: IC_mean={ic_mean:.4f}, "
                  f"ICIR={icir:.2f}, IC>0 ratio={result['ic_positive_ratio']:.1%}, "
                  f"Top10Ret={result.get('top10_return_mean', np.nan):+.2%}, "
                  f"P@10={result.get('precision_at_10', np.nan):.1%} "
                  f"(base={base_positive:.1%}), "
                  f"CLF_ACC={clf_acc:.2%}, CLF_AUC={auc_text}")

        return result

    def _clf_params(self, scale_pos_weight: float = 1.0) -> dict:
        return {
            "objective": "binary:logistic",
            "learning_rate": 0.05,
            "max_depth": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "min_child_weight": 3,
            "reg_alpha": 0.1,
            "reg_lambda": 0.5,
            "n_estimators": 500,
            "random_state": 42,
            "n_jobs": -1,
            "scale_pos_weight": scale_pos_weight,
        }

    def _multi_params(self) -> dict:
        return {
            "objective": "multi:softprob",
            "num_class": 3,
            "learning_rate": 0.05,
            "max_depth": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "min_child_weight": 3,
            "reg_alpha": 0.1,
            "reg_lambda": 0.5,
            "n_estimators": 500,
            "random_state": 42,
            "n_jobs": -1,
        }

    @staticmethod
    def _topk_metrics(df_test: pd.DataFrame, ks=(3, 5, 10)) -> dict:
        out = {}
        global_positive = df_test["y_true"].max()
        for k in ks:
            rows = []
            for _, g in df_test.groupby("date"):
                top = g.sort_values("y_pred", ascending=False).head(k)
                if top.empty:
                    continue
                hit = top["y_true"].eq(global_positive) if global_positive > 1 else top["y_true"].gt(0)
                rows.append({
                    "return": top["future_return"].mean(),
                    "win": (top["future_return"] > 0).mean(),
                    "precision": hit.mean(),
                    "n": len(top),
                })
            if rows:
                m = pd.DataFrame(rows)
                out[f"top{k}_return_mean"] = m["return"].mean()
                out[f"top{k}_win_rate"] = m["win"].mean()
                out[f"precision_at_{k}"] = m["precision"].mean()
            else:
                out[f"top{k}_return_mean"] = np.nan
                out[f"top{k}_win_rate"] = np.nan
                out[f"precision_at_{k}"] = np.nan
        return out

    # ================================================================
    # 5. 全流程训练
    # ================================================================
    def train(self, df: pd.DataFrame) -> dict:
        """
        主训练流程：
          1) 准备数据
          2) 时间序列交叉验证
          3) 汇总特征重要性
          4) 在全量数据上训练最终模型
        """
        print("=" * 60)
        print("  ML 训练流水线")
        print("=" * 60)

        # Step 1: 准备
        X, y, dates, realized_return = self.prepare_data(df)

        # Step 2: 时间序列 CV
        print(f"[INFO] TimeSeriesSplit (n_splits={self.n_splits})...")
        splits = self._get_date_splits(dates)

        self.cv_results = []
        all_importance = []

        for fold, (train_mask, test_mask) in enumerate(splits):
            X_train, y_train = X[train_mask], y[train_mask]
            X_test, y_test = X[test_mask], y[test_mask]
            dates_train = dates[train_mask]
            dates_test = dates[test_mask]
            ret_test = realized_return[test_mask]

            result = self._train_one_fold(
                X_train, y_train, X_test, y_test, dates_train, dates_test, ret_test, fold
            )

            # 记录特征重要性
            importance = result["model"].feature_importances_
            all_importance.append(importance)

            self.models.append(result["model"])
            self.cv_results.append({
                k: v for k, v in result.items() if k != "model"
            })

        # Step 3: 汇总特征重要性
        imp_df = pd.DataFrame(all_importance, columns=self.feature_names)
        imp_mean = imp_df.mean().sort_values(ascending=False)
        self.feature_importance_df = imp_mean.reset_index()
        self.feature_importance_df.columns = ["feature", "importance"]

        print("\n[INFO] 特征重要性 Top 10:")
        for _, row in self.feature_importance_df.head(10).iterrows():
            print(f"  {row['feature']:20s}: {row['importance']:.4f}")

        # Step 4: 全量数据训练最终模型
        sample_weight = self._sample_weight(dates)
        clf_params = None
        if self.target_task == "regression":
            print(f"\n[INFO] 训练回归模型 (兼容旧版收益幅度目标)...")
            self.best_model = xgb.XGBRegressor(**self.xgb_params)
            self.best_model.fit(X, y, sample_weight=sample_weight, verbose=False)
            self.best_clf = None
        else:
            print(f"\n[INFO] 训练候选池精排分类模型 ({self.target_task})...")
            if self.target_task == "binary":
                y_fit = y.astype(int)
                n_pos = y_fit.sum()
                n_neg = len(y_fit) - n_pos
                scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1
                clf_params = self._clf_params(scale_pos_weight)
                print(f"  类别分布: positive={n_pos} ({n_pos/len(y_fit):.1%}), "
                      f"negative={n_neg} ({n_neg/len(y_fit):.1%}), "
                      f"scale_pos_weight={scale_pos_weight:.2f}")
            else:
                y_fit = y.astype(int)
                clf_params = self._multi_params()
                counts = pd.Series(y_fit).value_counts().sort_index().to_dict()
                print(f"  三分类分布: {counts}")

            self.best_clf = xgb.XGBClassifier(**clf_params)
            self.best_clf.fit(X, y_fit, sample_weight=sample_weight, verbose=False)
            self.best_model = self.best_clf

        print("  最终模型已在全量样本上拟合；准确率/AUC/Precision@K 仅使用上方 CV 测试折口径。")

        # Step 6: 汇总指标
        summary = self._summarize()
        self.metadata = {
            "artifact_version": 1,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "feature_names": list(self.feature_names),
            "train_start": self.train_start,
            "train_end": self.train_end,
            "n_samples": int(len(X)),
            "n_features": int(len(self.feature_names)),
            "n_splits": int(self.n_splits),
            "xgb_params": self.xgb_params,
            "clf_params": clf_params,
            "target_task": self.target_task,
            "candidate_only": self.candidate_only,
            "time_decay_halflife_days": self.time_decay_halflife_days,
            "min_signal_proba": self.min_signal_proba,
            "cv_summary": self._json_safe(summary),
        }
        print("\n" + "=" * 60)
        print("  训练完成")
        print("=" * 60)
        print(f"  CV Rank IC mean : {summary['ic_mean_avg']:.4f}")
        print(f"  CV ICIR         : {summary['icir_avg']:.2f}")
        print(f"  CV IC>0 ratio   : {summary['ic_positive_avg']:.2%}")
        print(f"  CV MSE          : {summary['mse_avg']:.6f}" if not np.isnan(summary["mse_avg"]) else "  CV MSE          : N/A")
        print(f"  CV CLF Accuracy : {summary['clf_accuracy_avg']:.2%} (imbalanced, not primary)" if not np.isnan(summary["clf_accuracy_avg"]) else "  CV CLF Accuracy : N/A")
        print(f"  CV CLF AUC      : {summary['clf_auc_avg']:.4f}" if not np.isnan(summary["clf_auc_avg"]) else "  CV CLF AUC      : N/A")
        print(f"  CV Base HitRate : {summary['base_positive_rate_avg']:.2%}")
        print(f"  CV All Return   : {summary['all_return_mean_avg']:+.2%}")
        print(f"  CV Top10 Return : {summary['top10_return_mean_avg']:+.2%} "
              f"(excess {summary['top10_excess_return_avg']:+.2%})")
        print(f"  CV Precision@10 : {summary['precision_at_10_avg']:.2%} "
              f"(lift {summary['precision_at_10_lift']:.2f}x)")

        return summary

    def _summarize(self) -> dict:
        """汇总 CV 指标。"""
        df = pd.DataFrame(self.cv_results)
        summary = {
            "ic_mean_avg": df["ic_mean"].mean(),
            "ic_std_avg": df["ic_std"].mean(),
            "icir_avg": df["icir"].mean(),
            "ic_positive_avg": df["ic_positive_ratio"].mean(),
            "mse_avg": df["mse"].mean(),
            "mae_avg": df["mae"].mean(),
            "clf_accuracy_avg": df["clf_accuracy"].mean(),
            "clf_auc_avg": df["clf_auc"].mean(),
            "clf_logloss_avg": df["clf_logloss"].mean(),
            "base_positive_rate_avg": df["base_positive_rate"].mean(),
            "all_return_mean_avg": df["all_return_mean"].mean(),
        }
        for col in df.columns:
            if col.startswith("top") or col.startswith("precision_at_"):
                summary[f"{col}_avg"] = df[col].mean()
        for k in (3, 5, 10):
            p = summary.get(f"precision_at_{k}_avg", np.nan)
            r = summary.get(f"top{k}_return_mean_avg", np.nan)
            base_p = summary.get("base_positive_rate_avg", np.nan)
            base_r = summary.get("all_return_mean_avg", np.nan)
            summary[f"precision_at_{k}_lift"] = p / base_p if base_p and not np.isnan(p) else np.nan
            summary[f"top{k}_excess_return_avg"] = r - base_r if not np.isnan(r) and not np.isnan(base_r) else np.nan
        return summary

    # ================================================================
    # 6. 特征重要性可视化
    # ================================================================
    def plot_feature_importance(self, top_n: int = 15, save_path: str = None):
        """绘制特征重要性柱状图。"""
        if self.feature_importance_df is None:
            print("[WARN] 尚未训练，无法绘图。")
            return

        imp = self.feature_importance_df.head(top_n)
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.Blues(0.4 + 0.6 * imp["importance"] / imp["importance"].max())
        ax.barh(imp["feature"], imp["importance"], color=colors, edgecolor="gray")
        ax.invert_yaxis()
        ax.set_xlabel("Importance", fontsize=12)
        ax.set_title(f"XGBoost Feature Importance (Top {top_n})", fontsize=14)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[INFO] 特征重要性图已保存至: {save_path}")
        else:
            fig.savefig("feature_importance.png", dpi=150)
            print("[INFO] 特征重要性图已保存至: feature_importance.png")
        plt.close(fig)

    # ================================================================
    # 7. 保存模型
    # ================================================================
    def save_model(self, save_path: str, clf_save_path: str = None):
        """保存回归模型和分类模型到磁盘。"""
        if self.best_model is None:
            print("[WARN] 无模型可保存。")
            return
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(self.best_model, save_path)
        print(f"[INFO] 回归模型已保存至: {save_path}")
        if self.best_clf is not None:
            clf_path = clf_save_path or save_path.replace(".pkl", "_clf.pkl")
            joblib.dump(self.best_clf, clf_path)
            print(f"[INFO] 分类模型已保存至: {clf_path}")
        meta_path = save_path.replace(".pkl", ".meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self._json_safe(self.metadata), f, ensure_ascii=False, indent=2)
        print(f"[INFO] 模型元数据已保存至: {meta_path}")

    def load_model(self, path: str, clf_path: str = None):
        """加载预训练模型。"""
        self.best_model = joblib.load(path)
        print(f"[INFO] 回归模型已加载: {path}")
        meta_path = path.replace(".pkl", ".meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
            self.feature_names = list(self.metadata.get("feature_names", []))
            self.target_task = self.metadata.get("target_task", "regression")
            self.candidate_only = bool(self.metadata.get("candidate_only", self.candidate_only))
            self.min_signal_proba = float(self.metadata.get("min_signal_proba", self.min_signal_proba))
            print(f"[INFO] 模型元数据已加载: {meta_path}")
        else:
            self.metadata = {}
            self.feature_names = []
            self.target_task = "regression"
            print(f"[WARN] 模型元数据不存在: {meta_path}，将使用旧版动态列顺序。")
        clf_path = clf_path or path.replace(".pkl", "_clf.pkl")
        if os.path.exists(clf_path):
            self.best_clf = joblib.load(clf_path)
            print(f"[INFO] 分类模型已加载: {clf_path}")
        else:
            print(f"[WARN] 分类模型不存在: {clf_path}")

    # ================================================================
    # 8. 预测接口
    # ================================================================
    def _get_X(self, df: pd.DataFrame) -> np.ndarray:
        meta_cols = self._meta_cols(df)
        feature_cols = [c for c in df.columns if c not in meta_cols]
        if self.feature_names:
            missing = [c for c in self.feature_names if c not in df.columns]
            extra = [c for c in feature_cols if c not in self.feature_names]
            if missing or extra:
                raise ValueError(
                    "特征 schema 不匹配: "
                    f"missing={missing[:10]}, extra={extra[:10]}"
                )
            return df[self.feature_names].values
        self.feature_names = feature_cols
        return df[feature_cols].values

    @staticmethod
    def _json_safe(obj):
        if isinstance(obj, dict):
            return {k: MLModel._json_safe(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [MLModel._json_safe(v) for v in obj]
        if isinstance(obj, tuple):
            return [MLModel._json_safe(v) for v in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return None if np.isnan(obj) else float(obj)
        if pd.isna(obj) if not isinstance(obj, (str, bytes, bool)) else False:
            return None
        return obj

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """预测精排分。分类模型返回强势概率/强弱差值，回归模型返回预期收益。"""
        if self.best_model is None:
            raise RuntimeError("模型未训练或加载。")
        X = self._get_X(df)
        if self.best_clf is not None or self.target_task in ("binary", "multiclass"):
            proba = self.best_model.predict_proba(X)
            if proba.shape[1] == 2:
                return proba[:, 1]
            return proba[:, 2] - proba[:, 0]
        return self.best_model.predict(X)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """分类预测：强势概率 [0, 1]。三分类时返回 class=2 的概率。"""
        if self.best_clf is None and self.target_task == "regression":
            raise RuntimeError("分类模型未训练或加载。")
        model = self.best_clf or self.best_model
        proba = model.predict_proba(self._get_X(df))
        return proba[:, 1] if proba.shape[1] == 2 else proba[:, 2]


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from config.settings import DATA_PROCESSED_DIR, OUTPUT_MODELS_DIR, OUTPUT_FIGURES_DIR

    # 读取 feature_engine 输出
    df = pd.read_csv(
        os.path.join(DATA_PROCESSED_DIR, "features_labeled.csv"),
        dtype={"code": str},
    )
    df["date"] = pd.to_datetime(df["date"])
    print(f"加载数据: {df.shape}")

    # 训练
    trainer = MLModel(n_splits=3)
    summary = trainer.train(df)

    # 绘图
    trainer.plot_feature_importance(
        top_n=12,
        save_path=os.path.join(OUTPUT_FIGURES_DIR, "feature_importance.png"),
    )

    # 保存模型
    trainer.save_model(os.path.join(OUTPUT_MODELS_DIR, "xgboost_model.pkl"))
