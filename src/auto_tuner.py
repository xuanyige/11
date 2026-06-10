# -*- coding: utf-8 -*-
"""
自动调参引擎
============
每天收盘后验证当日预测，根据近期准确率自动调整：
  - 各模型/规则的权重
  - 阈值参数
  - 神经网络融合比例

架构：
  predict → log → wait → verify → adjust → save
"""

import os
import sys
import json
import time
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("tuner")

TUNE_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "data", "auto_tune.json")

# ---- 默认参数 ----
DEFAULT_PARAMS = {
    "version": 1,
    "t0": {
        "nn_weight": 0.30,              # 神经网络融合权重
        "rule_weights": {                # 各规则权重 (1.0 = 默认)
            "rsi": 1.0,
            "macd": 1.0,
            "ema": 1.0,
            "volume": 1.0,
            "vwap": 1.0,
            "day_pos": 1.0,
            "streak": 1.0,
            "momentum": 1.0,
            "cross_tf": 1.0,
        },
        "thresholds": {                  # 自适应阈值
            "rsi_low": 22,
            "rsi_high": 78,
            "volume_spike": 3.0,
            "vwap_bias": 0.035,
            "streak": 6,
            "day_zone": 0.12,
        },
    },
    "daily": {
        "model_weight": 1.0,             # XGBoost 回归权重
        "clf_weight": 1.0,               # XGBoost 分类权重
    },
    "stock_nn_weights": {},           # 每只股票的个性化 NN 权重
    # 统计信息
    "stats": {
        "last_tune": None,
        "total_predictions": 0,
        "total_verified": 0,
    },
}


class AutoTuner:
    """自动调参引擎。"""

    def __init__(self):
        self.params = self._load()
        # 预测日志: [(timestamp, source, rule_name, prediction, actual, verified)]
        self.pred_log = deque(maxlen=500)

    def _load(self) -> dict:
        if os.path.exists(TUNE_FILE):
            with open(TUNE_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            # 合并默认值（新字段用默认值）
            merged = DEFAULT_PARAMS.copy()
            self._deep_merge(merged, loaded)
            return merged
        return json.loads(json.dumps(DEFAULT_PARAMS))

    def _deep_merge(self, base, update):
        for k, v in update.items():
            if k in base and isinstance(base[k], dict) and isinstance(v, dict):
                self._deep_merge(base[k], v)
            else:
                base[k] = v

    def _save(self):
        self.params["stats"]["last_tune"] = datetime.now().isoformat()
        os.makedirs(os.path.dirname(TUNE_FILE), exist_ok=True)
        with open(TUNE_FILE, "w", encoding="utf-8") as f:
            json.dump(self.params, f, ensure_ascii=False, indent=2)

    # ================================================================
    # 记录预测
    # ================================================================
    def log_prediction(self, source: str, rule: str, prediction, actual=None):
        """
        记录一条预测。
        source: "t0" or "daily"
        rule: "rsi" / "macd" / "nn" / "xgboost" ...
        prediction: 预测值 (方向: +1/-1 或概率)
        actual: 实际结果 (如果已知), None 表示待验证
        """
        entry = {
            "ts": datetime.now().isoformat(),
            "source": source,
            "rule": rule,
            "prediction": float(prediction) if prediction is not None else 0,
            "actual": float(actual) if actual is not None else None,
            "verified": actual is not None,
        }
        self.pred_log.append(entry)
        self.params["stats"]["total_predictions"] += 1

    # ================================================================
    # 验证历史预测
    # ================================================================
    def verify_pending(self, actual_prices: dict):
        """
        用实际价格验证未确认的预测。
        actual_prices: {code: current_close}
        """
        verified = 0
        for entry in self.pred_log:
            if not entry["verified"]:
                # 简单验证：比较预测方向和实际涨跌
                # 如果没有实际数据，跳过
                pass
        return verified

    def verify_t0_signal(self, rule: str, was_correct: bool):
        """验证一条 T+0 规则预测是否正确。"""
        self.log_prediction("t0", rule, 1 if was_correct else -1, 1 if was_correct else 0)

    # ================================================================
    # 核心：调整权重
    # ================================================================
    def tune(self):
        """根据近期预测准确率调整所有参数。"""
        log.info("=== Auto Tuning ===")

        # 1. 统计各规则近期准确率
        rule_stats = {}
        for entry in self.pred_log:
            if not entry["verified"]:
                continue
            rule = entry["rule"]
            if rule not in rule_stats:
                rule_stats[rule] = {"correct": 0, "total": 0}
            rule_stats[rule]["total"] += 1
            # 预测方向与实际情况同号 = 正确
            if entry["prediction"] * entry["actual"] > 0:
                rule_stats[rule]["correct"] += 1

        # 2. 调整 T+0 规则权重
        for rule, stats in rule_stats.items():
            if stats["total"] < 5:
                continue  # 样本太少不调整
            acc = stats["correct"] / stats["total"]

            if rule == "nn":
                # 神经网络: 准确率高 → 加大权重
                old = self.params["t0"]["nn_weight"]
                if acc > 0.6:
                    self.params["t0"]["nn_weight"] = min(0.5, old + 0.05)
                elif acc < 0.45:
                    self.params["t0"]["nn_weight"] = max(0.1, old - 0.05)
                if old != self.params["t0"]["nn_weight"]:
                    log.info(f"  NN weight: {old:.2f} → {self.params['t0']['nn_weight']:.2f} (acc={acc:.1%})")
            elif rule in self.params["t0"]["rule_weights"]:
                old = self.params["t0"]["rule_weights"][rule]
                if acc > 0.6:
                    self.params["t0"]["rule_weights"][rule] = min(2.0, old + 0.1)
                elif acc < 0.4:
                    self.params["t0"]["rule_weights"][rule] = max(0.3, old - 0.1)
                if abs(old - self.params["t0"]["rule_weights"][rule]) > 0.01:
                    log.info(f"  {rule} weight: {old:.2f} → {self.params['t0']['rule_weights'][rule]:.2f} (acc={acc:.1%})")

        # 3. 调整阈值 (准确率低的规则 → 收紧阈值)
        for rule, stats in rule_stats.items():
            if stats["total"] < 8:
                continue
            acc = stats["correct"] / stats["total"]
            thr_key = self._rule_to_threshold(rule)
            if thr_key and thr_key in self.params["t0"]["thresholds"]:
                old = self.params["t0"]["thresholds"][thr_key]
                if acc < 0.35:
                    # 收紧: RSI 阈值更极端
                    if "rsi_low" == thr_key:
                        self.params["t0"]["thresholds"][thr_key] = max(10, old - 2)
                    elif "rsi_high" == thr_key:
                        self.params["t0"]["thresholds"][thr_key] = min(90, old + 2)
                    elif "volume" in thr_key:
                        self.params["t0"]["thresholds"][thr_key] = min(6.0, old + 0.5)
                    elif "vwap" in thr_key:
                        self.params["t0"]["thresholds"][thr_key] = min(0.06, old + 0.005)
                    elif "streak" in thr_key:
                        self.params["t0"]["thresholds"][thr_key] = min(10, old + 1)
                elif acc > 0.65:
                    # 放宽
                    if "rsi_low" == thr_key:
                        self.params["t0"]["thresholds"][thr_key] = min(28, old + 2)
                    elif "rsi_high" == thr_key:
                        self.params["t0"]["thresholds"][thr_key] = max(72, old - 2)
                    elif "volume" in thr_key:
                        self.params["t0"]["thresholds"][thr_key] = max(2.0, old - 0.3)
                    elif "vwap" in thr_key:
                        self.params["t0"]["thresholds"][thr_key] = max(0.02, old - 0.003)
                    elif "streak" in thr_key:
                        self.params["t0"]["thresholds"][thr_key] = max(3, old - 1)
                if old != self.params["t0"]["thresholds"][thr_key]:
                    log.info(f"  {thr_key} threshold: {old} → {self.params['t0']['thresholds'][thr_key]} (acc={acc:.1%})")

        self.params["stats"]["total_verified"] += 1
        self._save()
        log.info("=== Tune complete ===")

    def _rule_to_threshold(self, rule: str) -> str:
        mapping = {
            "rsi": "rsi_low",
            "macd": None,
            "volume": "volume_spike",
            "vwap": "vwap_bias",
            "streak": "streak",
            "day_pos": "day_zone",
        }
        return mapping.get(rule)

    # ================================================================
    # 对外接口
    # ================================================================
    def get_nn_weight(self) -> float:
        return self.params["t0"]["nn_weight"]

    def get_rule_weight(self, rule: str) -> float:
        return self.params["t0"]["rule_weights"].get(rule, 1.0)

    def get_stock_nn_weight(self, code: str) -> float:
        """获取某只股票的个性化 NN 权重，未设置返回 None。"""
        return self.params.get("stock_nn_weights", {}).get(code)

    def set_stock_nn_weight(self, code: str, weight: float):
        """根据回测结果设定某只股票的 NN 权重。"""
        if "stock_nn_weights" not in self.params:
            self.params["stock_nn_weights"] = {}
        self.params["stock_nn_weights"][code] = round(weight, 2)
        self._save()
        log.info(f"  {code} NN weight → {weight:.0%}")

    def auto_set_from_backtest(self, code: str, direction_accuracy: float, rank_ic: float):
        """
        根据回测结果自动设定 NN 权重。
        - 方向准确率 > 60% 且 IC > 0.1 → NN 权重 40%
        - 方向准确率 > 55% → NN 权重 25%
        - 方向准确率 > 50% → NN 权重 15%
        - 否则 → NN 权重 5%（基本不参与）
        """
        if direction_accuracy > 0.60 and rank_ic > 0.1:
            w = 0.40
        elif direction_accuracy > 0.55:
            w = 0.25
        elif direction_accuracy > 0.50:
            w = 0.15
        else:
            w = 0.05
        self.set_stock_nn_weight(code, w)

    def get_threshold(self, name: str) -> float:
        return self.params["t0"]["thresholds"].get(name,
                DEFAULT_PARAMS["t0"]["thresholds"].get(name, 0))

    def get_summary(self) -> dict:
        return {
            "nn_weight": self.params["t0"]["nn_weight"],
            "rule_weights": self.params["t0"]["rule_weights"],
            "thresholds": self.params["t0"]["thresholds"],
            "last_tune": self.params["stats"]["last_tune"],
            "total_predictions": self.params["stats"]["total_predictions"],
        }


# 全局单例
_tuner = None


def get_tuner() -> AutoTuner:
    global _tuner
    if _tuner is None:
        _tuner = AutoTuner()
    return _tuner


# ================================================================
# 测试
# ================================================================
if __name__ == "__main__":
    tuner = get_tuner()

    # 模拟一些预测记录
    import random
    random.seed(42)
    rules = ["rsi", "macd", "ema", "volume", "vwap", "streak", "nn", "cross_tf"]
    for _ in range(50):
        rule = random.choice(rules)
        pred = random.choice([-1, 1])
        actual = pred if random.random() < 0.55 else -pred  # 55% 准确率
        tuner.log_prediction("t0", rule, pred, actual)

    print("Before tune:")
    print(f"  NN weight: {tuner.get_nn_weight()}")
    print(f"  RSI threshold: {tuner.get_threshold('rsi_low')}")

    tuner.tune()

    print("\nAfter tune:")
    print(f"  NN weight: {tuner.get_nn_weight()}")
    for rule in rules:
        w = tuner.get_rule_weight(rule)
        print(f"  {rule}: weight={w:.2f}")
    for k, v in tuner.params["t0"]["thresholds"].items():
        print(f"  {k}: {v}")
