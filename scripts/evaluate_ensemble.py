# -*- coding: utf-8 -*-
"""Evaluate XGBoost + StockMixer weighted rank ensemble."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import OUTPUT_MODELS_DIR
from src.ensemble_ranker import EnsembleRankerEvaluator
from src.stock_mixer import load_processed


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate XGBoost + StockMixer rank ensemble")
    parser.add_argument("--data", default=None,
                        help="processed features csv, default data/processed/features_labeled.csv")
    parser.add_argument("--output", default=os.path.join(OUTPUT_MODELS_DIR, "ensemble_ranker_eval.json"),
                        help="evaluation json output")
    parser.add_argument("--cv-splits", type=int, default=3,
                        help="time-series CV splits")
    parser.add_argument("--xgb-weight", type=float, default=0.7,
                        help="ensemble weight for XGBoost date-zscore")
    parser.add_argument("--stock-mixer-weight", type=float, default=0.3,
                        help="ensemble weight for StockMixer date-zscore")
    parser.add_argument("--xgb-estimators", type=int, default=500,
                        help="XGBoost trees per fold")
    parser.add_argument("--weight-grid", default="0,0.25,0.5,0.7,0.85,1.0",
                        help="comma separated XGBoost weights to evaluate after one training run")
    parser.add_argument("--sm-epochs", type=int, default=8,
                        help="StockMixer epochs per fold")
    parser.add_argument("--sm-lookback", type=int, default=16,
                        help="StockMixer daily lookback")
    parser.add_argument("--sm-hidden-size", type=int, default=96,
                        help="StockMixer hidden size")
    parser.add_argument("--sm-market-tokens", type=int, default=8,
                        help="StockMixer market tokens")
    parser.add_argument("--sm-rank-loss-weight", type=float, default=0.15,
                        help="StockMixer pairwise rank loss weight")
    parser.add_argument("--sm-max-stocks-per-date", type=int, default=256,
                        help="cap stocks sampled per day for StockMixer")
    return parser.parse_args()


def main():
    args = parse_args()
    df = load_processed(args.data)
    weight_grid = [float(x.strip()) for x in args.weight_grid.split(",") if x.strip()]
    evaluator = EnsembleRankerEvaluator(
        n_splits=args.cv_splits,
        xgb_weight=args.xgb_weight,
        stock_mixer_weight=args.stock_mixer_weight,
        xgb_estimators=args.xgb_estimators,
        sm_epochs=args.sm_epochs,
        sm_lookback=args.sm_lookback,
        sm_hidden_size=args.sm_hidden_size,
        sm_market_tokens=args.sm_market_tokens,
        sm_rank_loss_weight=args.sm_rank_loss_weight,
        sm_max_stocks_per_date=args.sm_max_stocks_per_date,
        weight_grid=weight_grid,
    )
    evaluator.run(df, save_path=args.output)


if __name__ == "__main__":
    main()
