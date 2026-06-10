# -*- coding: utf-8 -*-
"""Train per-stock T+0 rule thresholds."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rule_threshold_optimizer import RuleThresholdOptimizer, ThresholdSearchConfig


def parse_args():
    parser = argparse.ArgumentParser(description="Train per-stock T+0 rule thresholds")
    parser.add_argument("codes", nargs="+", help="stock codes, e.g. 603308 600330")
    parser.add_argument("--lookback-days", type=int, default=120,
                        help="5min history days to use")
    parser.add_argument("--trials", type=int, default=120,
                        help="random threshold candidates")
    parser.add_argument("--cv-splits", type=int, default=3,
                        help="walk-forward date splits")
    parser.add_argument("--min-trade-interval", type=int, default=3,
                        help="minimum 5min bars between target changes")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = ThresholdSearchConfig(
        lookback_days=args.lookback_days,
        n_trials=args.trials,
        n_splits=args.cv_splits,
        min_trade_interval=args.min_trade_interval,
    )
    for code in args.codes:
        RuleThresholdOptimizer(code, cfg).train(save=True)


if __name__ == "__main__":
    main()

