# -*- coding: utf-8 -*-
"""
分钟级数据本地缓存
==================
解决监控线程每 5 分钟全量下载 60 天 5 分钟 K 线的 I/O 阻塞问题。

策略:
  - 每只股票独立缓存为 Parquet 文件 (data/cache/{code}_5min.parquet)
  - 同一天内：增量拉取新 K 线，追加到缓存
  - 跨天/缓存不存在：全量刷新
  - 线程安全：写入时加文件锁
"""

import os
import sys
import threading
import pandas as pd
from datetime import datetime, date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "data", "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

_write_locks = {}
_locks_guard = threading.Lock()


def _get_lock(code: str) -> threading.Lock:
    with _locks_guard:
        if code not in _write_locks:
            _write_locks[code] = threading.Lock()
        return _write_locks[code]


def _cache_path(code: str) -> str:
    return os.path.join(CACHE_DIR, f"{code}_5min.parquet")


def load_cached(code: str) -> pd.DataFrame:
    """读取本地缓存的 5 分钟数据。不存在返回空 DataFrame。"""
    path = _cache_path(code)
    if os.path.exists(path):
        try:
            df = pd.read_parquet(path)
            df["datetime"] = pd.to_datetime(df["datetime"])
            return df.sort_values("datetime").reset_index(drop=True)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def _is_same_trading_day(dt1, dt2) -> bool:
    """判断两个时间是否在同一交易日。"""
    d1 = dt1.date() if hasattr(dt1, 'date') else dt1
    d2 = dt2.date() if hasattr(dt2, 'date') else dt2
    return d1 == d2


def fetch_5min(code: str, lookback_days: int = 60, force_refresh: bool = False) -> pd.DataFrame:
    """
    智能获取 5 分钟 K 线数据。

    1. 检查本地缓存
    2. 同一天内 → 增量拉取（只取新 K 线）
    3. 跨天或无缓存 → 全量下载

    返回: 5 分钟 K 线 DataFrame（含 datetime, open, high, low, close, volume）
    """
    import akshare as ak

    code = str(code).strip().zfill(6)
    tx_code = f"sz{code}" if code.startswith(("0", "2", "3")) else f"sh{code}"
    lock = _get_lock(code)

    with lock:
        cached = load_cached(code)

        if not force_refresh and not cached.empty:
            last_cached = cached["datetime"].max()
            today = date.today()

            # 同一交易日：增量拉取
            if _is_same_trading_day(last_cached.date(), today):
                try:
                    new_bars = ak.stock_zh_a_minute(symbol=tx_code, period="5")
                    if new_bars is not None and not new_bars.empty:
                        new_bars = new_bars.rename(columns={"day": "datetime"})
                        new_bars["datetime"] = pd.to_datetime(new_bars["datetime"])
                        new_bars = new_bars[new_bars["datetime"] > last_cached]

                        if len(new_bars) > 0:
                            df = pd.concat([cached, new_bars], ignore_index=True)
                            df = df.sort_values("datetime").reset_index(drop=True)
                            # 只保留 lookback_days 内的数据
                            cutoff = df["datetime"].max() - pd.Timedelta(days=lookback_days)
                            df = df[df["datetime"] >= cutoff]
                            df.to_parquet(_cache_path(code), index=False)
                            return df
                    # 无新数据，返回缓存
                    return cached
                except Exception:
                    # 增量失败 → 回退到全量
                    pass

        # 全量下载
        try:
            df = ak.stock_zh_a_minute(symbol=tx_code, period="5")
            if df is None or df.empty:
                raise RuntimeError(f"Failed to fetch 5min data for {code}")

            df = df.rename(columns={"day": "datetime"})
            df["datetime"] = pd.to_datetime(df["datetime"])
            for col in ["open", "high", "low", "close", "volume"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df.sort_values("datetime").reset_index(drop=True)

            cutoff = df["datetime"].max() - pd.Timedelta(days=lookback_days)
            df = df[df["datetime"] >= cutoff]

            df.to_parquet(_cache_path(code), index=False)
            return df
        except Exception as e:
            # 下载失败但有缓存 → 用缓存兜底
            if not cached.empty:
                return cached
            raise RuntimeError(f"Download failed and no cache: {e}")


def invalidate_cache(code: str = None):
    """清除缓存。不传 code 则清除全部。"""
    if code:
        path = _cache_path(str(code).strip().zfill(6))
        if os.path.exists(path):
            os.remove(path)
    else:
        for f in os.listdir(CACHE_DIR):
            if f.endswith("_5min.parquet"):
                os.remove(os.path.join(CACHE_DIR, f))


def cache_stats() -> dict:
    """缓存统计。"""
    files = [f for f in os.listdir(CACHE_DIR) if f.endswith("_5min.parquet")]
    total_size = sum(os.path.getsize(os.path.join(CACHE_DIR, f)) for f in files)
    return {
        "cached_stocks": len(files),
        "total_size_mb": round(total_size / 1024 / 1024, 2),
        "cache_dir": CACHE_DIR,
    }


if __name__ == "__main__":
    # 测试
    code = "600105"
    print(f"Fetching {code} 5-min data with cache...")
    df = fetch_5min(code)
    print(f"  -> {len(df)} bars, {df['datetime'].min()} ~ {df['datetime'].max()}")
    print(f"  Cache stats: {cache_stats()}")
