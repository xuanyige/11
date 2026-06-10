# -*- coding: utf-8 -*-
"""
多因子ML量化选股框架 - 全流程测试入口
======================================
用法: python scripts/main.py

配置说明:
  N_TEST_STOCKS : 快速测试的股票数量 (5~10)
  RUN_STAGE     : 1=数据下载, 2=+特征工程, 3=+模型训练
  SKIP_STAGE1   : True=跳过下载，使用已保存的CSV
  USE_FULL      : True=下载全部300只沪深300成分股
"""

import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import DataLoader, quick_test
from src.feature_engine import FeatureEngine
from src.ml_model import MLModel
from config.settings import DATA_RAW_DIR, OUTPUT_MODELS_DIR, OUTPUT_FIGURES_DIR

def parse_args():
    parser = argparse.ArgumentParser(description="多因子 ML 量化选股训练流水线")
    parser.add_argument("--stage", type=int, default=3, choices=[1, 2, 3],
                        help="运行阶段: 1=下载, 2=特征工程, 3=训练")
    parser.add_argument("--refresh-data", action="store_true",
                        help="重新下载行情数据；默认使用 data/raw/csi300_daily_factors.csv")
    parser.add_argument("--sample-size", type=int, default=5,
                        help="非 full 模式下下载的样本股票数量")
    parser.add_argument("--full", action="store_true",
                        help="重新下载时使用完整中证800股票池；默认只下载 sample-size 只")
    parser.add_argument("--cv-splits", type=int, default=3,
                        help="时间序列交叉验证折数")
    parser.add_argument("--label-type", default="top20",
                        choices=["top20", "relative", "trinary", "trade_segment", "regression", "classification"],
                        help="训练目标: 默认 top20=未来收益进入截面 Top 20%%")
    parser.add_argument("--no-candidate-only", action="store_true",
                        help="关闭候选池过滤，退回全样本训练")
    parser.add_argument("--min-signal-proba", type=float, default=0.60,
                        help="高置信输出阈值，写入模型元数据供预测器使用")
    parser.add_argument("--decay-halflife", type=int, default=252,
                        help="时间衰减样本权重半衰期，单位交易日；<=0 表示关闭")
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 60)
    print("  多因子ML量化选股框架 - 全流程测试")
    print("=" * 60)
    print(f"[CONFIG] stage={args.stage}, data_mode={'refresh' if args.refresh_data else 'cache'}, "
          f"full={args.full}, sample_size={args.sample_size}, cv={args.cv_splits}")

    # ================================================================
    # 阶段 1: 数据下载
    # ================================================================
    raw = None
    if args.refresh_data:
        print(f"\n{'=' * 60}")
        print("  阶段 1: 数据下载")
        print(f"{'=' * 60}")

        if args.full:
            loader = DataLoader()
            raw = loader.run()
        else:
            print(f"[MODE] 快速模式：下载前 {args.sample_size} 只成分股")
            raw = quick_test(n_stocks=args.sample_size, source="tx")

        if raw is None or raw.empty:
            print("[FAIL] 数据下载失败，终止。")
            return

        print(f"\n[阶段 1 完成] {raw.shape[0]} 行 x {raw.shape[1]} 列")
        print(f"  股票数: {raw['code'].nunique()}, "
              f"日期: {raw['date'].min()} ~ {raw['date'].max()}")
    else:
        import pandas as pd
        path = os.path.join(DATA_RAW_DIR, "csi300_daily_factors.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"缓存数据不存在: {path}。请加 --refresh-data 下载。")
        raw = pd.read_csv(path, dtype={"code": str})
        raw["date"] = pd.to_datetime(raw["date"])
        print(f"\n[阶段 1] 使用缓存: {path}")
        print(f"  缓存数据: {raw.shape}, 日期: {raw['date'].min().date()} ~ {raw['date'].max().date()}")

    if args.stage < 2:
        return

    # ================================================================
    # 阶段 2: 特征工程
    # ================================================================
    print(f"\n{'=' * 60}")
    print("  阶段 2: 特征工程")
    print(f"{'=' * 60}")

    processed = FeatureEngine(forward_period=5, label_type=args.label_type).run(raw, save_csv=True)

    print(f"\n[阶段 2 完成] {processed.shape[0]} 行 x {processed.shape[1]} 列")
    print(f"  label 均值={processed['label'].mean():.4f}, "
          f"标准差={processed['label'].std():.4f}")

    if args.stage < 3:
        return

    # ================================================================
    # 阶段 3: 模型训练
    # ================================================================
    print(f"\n{'=' * 60}")
    print("  阶段 3: XGBoost 模型训练")
    print(f"{'=' * 60}")

    trainer = MLModel(
        n_splits=args.cv_splits,
        candidate_only=not args.no_candidate_only,
        time_decay_halflife_days=args.decay_halflife,
        min_signal_proba=args.min_signal_proba,
    )
    result = trainer.train(processed)
    print(f"  CV Rank IC 均值={result['ic_mean_avg']:.4f}, "
          f"ICIR={result['icir_avg']:.2f}, MSE={result['mse_avg']:.6f}")

    trainer.plot_feature_importance(
        top_n=12,
        save_path=os.path.join(OUTPUT_FIGURES_DIR, "feature_importance.png"),
    )

    trainer.save_model(os.path.join(OUTPUT_MODELS_DIR, "xgboost_model.pkl"))

    print("\n" + "=" * 60)
    print("  全流程结束")
    print("=" * 60)
    print(f"  阶段 1 - 数据模式 : {'重新下载' if args.refresh_data else '缓存'}")
    print(f"  数据日期范围     : {processed['date'].min().date()} ~ {processed['date'].max().date()}")
    print(f"  阶段 2 - 特征工程 : 完成")
    print(f"  阶段 3 - 模型训练 : 完成")
    print(f"  模型文件 : {os.path.join(OUTPUT_MODELS_DIR, 'xgboost_model.pkl')}")
    print(f"  图表文件 : {os.path.join(OUTPUT_FIGURES_DIR, 'feature_importance.png')}")


if __name__ == "__main__":
    main()
