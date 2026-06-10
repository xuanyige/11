# -*- coding: utf-8 -*-
"""
逐笔成交资金流/单数差近似因子
============================

免费接口拿不到 Level-2 逐笔委托单数量，因此这里用腾讯逐笔成交近似：

近似单数差 = 卖盘成交笔数 - 买盘成交笔数

注意：
- 这不是精确的 Level-2 委托单数差。
- 正值按原始“单数差”含义解释为：买盘成交笔数更少，若同时买盘金额不弱，
  可能代表买单更大、更集中。
"""

from __future__ import annotations

import os
import time
from functools import lru_cache

import numpy as np
import pandas as pd

ORDER_FLOW_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "cache", "order_flow",
)
os.makedirs(ORDER_FLOW_DIR, exist_ok=True)

ORDER_FLOW_FEATURE_COLS = [
    "of_tick_count_diff_ratio",
    "of_active_amount_diff_ratio",
    "of_large_amount_diff_ratio",
    "of_buy_count",
    "of_sell_count",
    "of_large_count_diff",
]


def _tx_symbol(code: str) -> str:
    code = str(code).strip().zfill(6)
    return f"sz{code}" if code.startswith(("0", "2", "3")) else f"sh{code}"


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0.0)


@lru_cache(maxsize=256)
def _fetch_tick_cached(symbol: str, cache_minute: int) -> pd.DataFrame:
    import akshare as ak

    return ak.stock_zh_a_tick_tx_js(symbol=symbol)


def fetch_tick_tx(code: str, cache_seconds: int = 30) -> pd.DataFrame:
    """拉取腾讯逐笔成交。短 TTL 避免同一分钟重复请求。"""
    bucket = int(time.time() // max(1, cache_seconds))
    return _fetch_tick_cached(_tx_symbol(code), bucket).copy()


def calc_order_flow_from_ticks(df: pd.DataFrame,
                               large_amount: float = None) -> dict:
    large_amount = large_amount or float(os.getenv("ORDER_FLOW_LARGE_AMOUNT", "500000"))
    if df is None or df.empty or "性质" not in df.columns:
        return {
            "available": False,
            "reason": "empty_tick",
        }

    work = df.copy()
    work["成交金额"] = _num(work.get("成交金额", 0))
    nature = work["性质"].astype(str)
    buy = nature.str.contains("买", na=False)
    sell = nature.str.contains("卖", na=False)

    buy_count = int(buy.sum())
    sell_count = int(sell.sum())
    neutral_count = int((~buy & ~sell).sum())
    buy_amount = float(work.loc[buy, "成交金额"].sum())
    sell_amount = float(work.loc[sell, "成交金额"].sum())
    total_count = buy_count + sell_count
    total_amount = buy_amount + sell_amount

    large = work["成交金额"] >= large_amount
    buy_large_count = int((buy & large).sum())
    sell_large_count = int((sell & large).sum())
    buy_large_amount = float(work.loc[buy & large, "成交金额"].sum())
    sell_large_amount = float(work.loc[sell & large, "成交金额"].sum())
    large_total_amount = buy_large_amount + sell_large_amount

    tick_count_diff = sell_count - buy_count
    tick_count_diff_ratio = tick_count_diff / total_count if total_count > 0 else 0.0
    active_amount_diff = buy_amount - sell_amount
    active_amount_diff_ratio = active_amount_diff / total_amount if total_amount > 0 else 0.0
    large_count_diff = buy_large_count - sell_large_count
    large_amount_diff = buy_large_amount - sell_large_amount
    large_amount_diff_ratio = (
        large_amount_diff / large_total_amount if large_total_amount > 0 else 0.0
    )

    return {
        "available": True,
        "buy_count": buy_count,
        "sell_count": sell_count,
        "neutral_count": neutral_count,
        "tick_count_diff": tick_count_diff,
        "tick_count_diff_ratio": float(tick_count_diff_ratio),
        "buy_amount": buy_amount,
        "sell_amount": sell_amount,
        "active_amount_diff": active_amount_diff,
        "active_amount_diff_ratio": float(active_amount_diff_ratio),
        "large_amount_threshold": large_amount,
        "buy_large_count": buy_large_count,
        "sell_large_count": sell_large_count,
        "large_count_diff": large_count_diff,
        "buy_large_amount": buy_large_amount,
        "sell_large_amount": sell_large_amount,
        "large_amount_diff": large_amount_diff,
        "large_amount_diff_ratio": float(large_amount_diff_ratio),
    }


def fetch_order_flow(code: str) -> dict:
    """拉取并计算逐笔成交单数差近似因子。"""
    try:
        df = fetch_tick_tx(code)
        result = calc_order_flow_from_ticks(df)
        result["code"] = str(code).zfill(6)
        result["rows"] = int(len(df)) if df is not None else 0
        return result
    except Exception as e:
        return {
            "available": False,
            "code": str(code).zfill(6),
            "reason": str(e)[:160],
        }


def _snapshot_path(code: str) -> str:
    return os.path.join(ORDER_FLOW_DIR, f"{str(code).zfill(6)}_order_flow.csv")


def flow_to_feature_row(flow: dict, dt=None) -> dict:
    """把原始逐笔统计转成神经网络可用特征行。"""
    return {
        "datetime": pd.Timestamp(dt or pd.Timestamp.now()).floor("min"),
        "of_tick_count_diff_ratio": float(flow.get("tick_count_diff_ratio", 0)),
        "of_active_amount_diff_ratio": float(flow.get("active_amount_diff_ratio", 0)),
        "of_large_amount_diff_ratio": float(flow.get("large_amount_diff_ratio", 0)),
        "of_buy_count": float(flow.get("buy_count", 0)),
        "of_sell_count": float(flow.get("sell_count", 0)),
        "of_large_count_diff": float(flow.get("large_count_diff", 0)),
    }


def save_order_flow_snapshot(code: str, flow: dict, dt=None):
    """保存一次单数差快照，供后续 T+0 神经网络重训使用。"""
    if not flow or not flow.get("available"):
        return
    code = str(code).zfill(6)
    path = _snapshot_path(code)
    row = flow_to_feature_row(flow, dt=dt)
    row["code"] = code
    new_df = pd.DataFrame([row])
    if os.path.exists(path):
        try:
            old = pd.read_csv(path, dtype={"code": str})
            old["datetime"] = pd.to_datetime(old["datetime"])
            df = pd.concat([old, new_df], ignore_index=True)
        except Exception:
            df = new_df
    else:
        df = new_df
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = (
        df.drop_duplicates(subset=["datetime"], keep="last")
        .sort_values("datetime")
        .tail(20000)
    )
    df.to_csv(path, index=False, encoding="utf-8-sig")


def load_order_flow_history(code: str) -> pd.DataFrame:
    path = _snapshot_path(code)
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, dtype={"code": str})
        df["datetime"] = pd.to_datetime(df["datetime"])
        for col in ORDER_FLOW_FEATURE_COLS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        return df.sort_values("datetime").reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def attach_order_flow_features(df: pd.DataFrame,
                               code: str,
                               latest_flow: dict = None,
                               live_fill_lookback: int = 60) -> pd.DataFrame:
    """
    按时间把单数差快照合并到 5min K 线。

    - 历史训练：只使用已落盘的快照，避免把当前信息灌入过去。
    - 实时预测：如果传入 latest_flow，将最近 lookback 根 K 线填入当前快照，
      作为“当前盘口状态”输入。
    """
    out = df.copy()
    out["datetime"] = pd.to_datetime(out["datetime"])
    for col in ORDER_FLOW_FEATURE_COLS:
        if col not in out.columns:
            out[col] = 0.0

    hist = load_order_flow_history(code)
    if not hist.empty:
        merge_cols = ["datetime"] + [c for c in ORDER_FLOW_FEATURE_COLS if c in hist.columns]
        left = out.sort_values("datetime")
        right = hist[merge_cols].sort_values("datetime")
        merged = pd.merge_asof(
            left,
            right,
            on="datetime",
            direction="backward",
            tolerance=pd.Timedelta("10min"),
            suffixes=("", "_hist"),
        )
        for col in ORDER_FLOW_FEATURE_COLS:
            hcol = f"{col}_hist"
            if hcol in merged.columns:
                merged[col] = merged[hcol].fillna(merged[col]).fillna(0.0)
                merged = merged.drop(columns=[hcol])
        out = merged.sort_values("datetime").reset_index(drop=True)

    if latest_flow and latest_flow.get("available") and len(out) > 0:
        row = flow_to_feature_row(latest_flow)
        idx = out.tail(live_fill_lookback).index
        for col in ORDER_FLOW_FEATURE_COLS:
            out.loc[idx, col] = float(row.get(col, 0.0))

    for col in ORDER_FLOW_FEATURE_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    return out


def format_order_flow(flow: dict) -> str:
    if not flow or not flow.get("available"):
        return "N/A"
    return (
        f"单数差近似 {flow.get('tick_count_diff', 0):+d} "
        f"({flow.get('tick_count_diff_ratio', 0):+.1%}); "
        f"主动金额差 {flow.get('active_amount_diff_ratio', 0):+.1%}; "
        f"大单金额差 {flow.get('large_amount_diff_ratio', 0):+.1%}"
    )
