# -*- coding: utf-8 -*-
"""Train StockMixer-lite on data/processed/features_labeled.csv."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import OUTPUT_MODELS_DIR
from src.stock_mixer import StockMixerLiteTrainer, load_processed


def parse_args():
    parser = argparse.ArgumentParser(description="Train StockMixer-lite daily ranker")
    parser.add_argument("--data", default=None,
                        help="processed features csv, default data/processed/features_labeled.csv")
    parser.add_argument("--output", default=os.path.join(OUTPUT_MODELS_DIR, "stock_mixer_lite.pt"),
                        help="model output path")
    parser.add_argument("--lookback", type=int, default=16,
                        help="daily lookback window")
    parser.add_argument("--epochs", type=int, default=8,
                        help="epochs per CV fold and final fit")
    parser.add_argument("--cv-splits", type=int, default=3,
                        help="time-series CV splits")
    parser.add_argument("--hidden-size", type=int, default=96,
                        help="hidden embedding size")
    parser.add_argument("--market-tokens", type=int, default=8,
                        help="number of market state tokens")
    parser.add_argument("--max-stocks-per-date", type=int, default=256,
                        help="cap stocks sampled per trading day")
    parser.add_argument("--min-stocks-per-date", type=int, default=20,
                        help="drop dates with fewer usable stocks")
    parser.add_argument("--objective", default="rank_regression",
                        choices=["rank_regression", "classification"],
                        help="rank_regression learns return ranking; classification reproduces Top20 BCE")
    parser.add_argument("--rank-loss-weight", type=float, default=0.15,
                        help="pairwise ranking loss weight")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="learning rate")
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="dropout")
    parser.add_argument("--device", default=None,
                        help="cuda, cpu, or default auto")
    return parser.parse_args()


def main():
    args = parse_args()
    df = load_processed(args.data)
    trainer = StockMixerLiteTrainer(
        lookback=args.lookback,
        hidden_size=args.hidden_size,
        market_tokens=args.market_tokens,
        dropout=args.dropout,
        lr=args.lr,
        epochs=args.epochs,
        n_splits=args.cv_splits,
        max_stocks_per_date=args.max_stocks_per_date,
        min_stocks_per_date=args.min_stocks_per_date,
        objective=args.objective,
        rank_loss_weight=args.rank_loss_weight,
        device=args.device,
    )
    trainer.train(df, save_path=args.output)


if __name__ == "__main__":
    main()
