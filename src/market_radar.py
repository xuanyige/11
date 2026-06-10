# -*- coding: utf-8 -*-
"""
盘中板块与候选股雷达
====================
先用低成本的全市场/板块快照筛出热点，再对少量候选股运行 T+0 精筛。
"""

import os
import re
import sys
import time
import logging
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from datetime import datetime

import numpy as np
import pandas as pd

log = logging.getLogger("market_radar")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@contextmanager
def _direct_akshare_env():
    """AkShare 的东方财富接口有时不适合走系统代理；只在行情请求内临时直连。"""
    keys = ["NO_PROXY", "no_proxy"]
    old = {k: os.environ.get(k) for k in keys}
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _num(value, default=0.0):
    if value is None:
        return default
    try:
        if isinstance(value, str):
            value = value.replace(",", "").replace("%", "").replace("亿", "")
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def _first_col(df: pd.DataFrame, names: list[str]):
    for name in names:
        if name in df.columns:
            return name
    return None


def _norm_code(value) -> str:
    digits = re.sub(r"\D", "", str(value))
    return digits[-6:].zfill(6) if digits else ""


@dataclass
class RadarSignal:
    code: str
    name: str
    sector: str
    sector_type: str
    radar_score: float
    reason: str
    close: float | None = None
    pct_change: float | None = None
    amount: float | None = None
    fund_flow: float | None = None
    t0_signal: str | None = None
    t0_score: float | None = None
    t0_direction: str | None = None
    t0_time: str | None = None

    def to_dict(self):
        return asdict(self)


class MarketRadar:
    """热板块 + 候选股 + T+0 精筛。"""

    def __init__(
        self,
        top_sectors: int = None,
        max_candidates: int = None,
        t0_limit: int = None,
        min_amount: float = None,
        max_pct_chg: float = None,
        min_pct_chg: float = None,
        include_concepts: bool = True,
    ):
        self.top_sectors = top_sectors if top_sectors is not None else int(os.getenv("RADAR_TOP_SECTORS", "5"))
        self.max_candidates = max_candidates if max_candidates is not None else int(os.getenv("RADAR_MAX_CANDIDATES", "40"))
        self.t0_limit = t0_limit if t0_limit is not None else int(os.getenv("RADAR_T0_LIMIT", "12"))
        self.min_amount = min_amount if min_amount is not None else float(os.getenv("RADAR_MIN_AMOUNT", "80000000"))
        self.max_pct_chg = max_pct_chg if max_pct_chg is not None else float(os.getenv("RADAR_MAX_PCT_CHG", "7.5"))
        self.min_pct_chg = min_pct_chg if min_pct_chg is not None else float(os.getenv("RADAR_MIN_PCT_CHG", "-2.0"))
        self.include_concepts = include_concepts
        self.spot_source = os.getenv("RADAR_SPOT_SOURCE", "auto").lower()
        self.sector_source = os.getenv("RADAR_SECTOR_SOURCE", "auto").lower()
        self.account_mode = os.getenv("RADAR_ACCOUNT_MODE", "normal").lower()
        self._sector_members_cache: dict[tuple[str, str], set[str]] = {}

    # ------------------------------------------------------------------
    # 数据获取
    # ------------------------------------------------------------------
    def load_spot(self) -> pd.DataFrame:
        import akshare as ak

        if self.spot_source == "cache":
            return self._normalize_spot(self._load_spot_from_cache())
        if self.spot_source == "sina":
            try:
                return self._normalize_spot(ak.stock_zh_a_spot())
            except Exception as e:
                log.warning("sina spot failed, fallback cache: %s", e)
                return self._normalize_spot(self._load_spot_from_cache())

        try:
            df = ak.stock_zh_a_spot_em()
        except Exception as e:
            log.warning("eastmoney spot failed, retry direct/tencent: %s", e)
            try:
                with _direct_akshare_env():
                    df = ak.stock_zh_a_spot_em()
            except Exception as e2:
                log.warning("eastmoney direct failed, fallback stock_zh_a_spot: %s", e2)
                try:
                    df = ak.stock_zh_a_spot()
                except Exception as e3:
                    log.warning("stock_zh_a_spot failed, fallback cache: %s", e3)
                    df = self._load_spot_from_cache()
        if df is None or df.empty:
            df = self._load_spot_from_cache()
        return self._normalize_spot(df)

    def _load_spot_from_cache(self) -> pd.DataFrame:
        from config.settings import DATA_RAW_DIR

        path = os.path.join(DATA_RAW_DIR, "csi300_daily_factors.csv")
        if not os.path.exists(path):
            raise RuntimeError("实时行情为空，且本地行情缓存不存在")
        raw = pd.read_csv(path, dtype={"code": str})
        raw["date"] = pd.to_datetime(raw["date"])
        latest = raw[raw["date"] == raw["date"].max()].copy()
        latest = latest.rename(columns={"close": "最新价", "pct_change": "涨跌幅", "volume": "成交额"})
        latest["名称"] = latest["code"]
        latest["代码"] = latest["code"]
        log.warning("using cached daily spot fallback: %s rows date=%s", len(latest), latest["date"].max().date())
        return latest

    def load_sector_flow(self) -> pd.DataFrame:
        if self.sector_source == "none":
            return pd.DataFrame()
        frames = []
        for sector_type, ak_type in [
            ("industry", "行业资金流"),
            ("concept", "概念资金流"),
        ]:
            if sector_type == "concept" and not self.include_concepts:
                continue
            try:
                import akshare as ak
                try:
                    df = ak.stock_sector_fund_flow_rank(indicator="今日", sector_type=ak_type)
                except Exception:
                    with _direct_akshare_env():
                        df = ak.stock_sector_fund_flow_rank(indicator="今日", sector_type=ak_type)
                if df is not None and not df.empty:
                    frames.append(self._normalize_sector_flow(df, sector_type))
            except Exception as e:
                log.warning("sector flow failed %s: %s", ak_type, e)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def load_sector_boards(self) -> pd.DataFrame:
        if self.sector_source == "none":
            return pd.DataFrame()
        frames = []
        try:
            import akshare as ak
            try:
                df = ak.stock_board_industry_name_em()
            except Exception:
                with _direct_akshare_env():
                    df = ak.stock_board_industry_name_em()
            if df is not None and not df.empty:
                frames.append(self._normalize_board(df, "industry"))
        except Exception as e:
            log.warning("industry board failed: %s", e)
        if self.include_concepts:
            try:
                import akshare as ak
                try:
                    df = ak.stock_board_concept_name_em()
                except Exception:
                    with _direct_akshare_env():
                        df = ak.stock_board_concept_name_em()
                if df is not None and not df.empty:
                    frames.append(self._normalize_board(df, "concept"))
            except Exception as e:
                log.warning("concept board failed: %s", e)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def load_sector_members(self, sector: str, sector_type: str) -> set[str]:
        key = (sector_type, sector)
        if key in self._sector_members_cache:
            return self._sector_members_cache[key]
        try:
            import akshare as ak
            if sector_type == "concept":
                try:
                    df = ak.stock_board_concept_cons_em(symbol=sector)
                except Exception:
                    with _direct_akshare_env():
                        df = ak.stock_board_concept_cons_em(symbol=sector)
            else:
                try:
                    df = ak.stock_board_industry_cons_em(symbol=sector)
                except Exception:
                    with _direct_akshare_env():
                        df = ak.stock_board_industry_cons_em(symbol=sector)
            code_col = _first_col(df, ["代码", "股票代码", "code"])
            codes = set(df[code_col].astype(str).str.zfill(6)) if code_col else set()
        except Exception as e:
            log.warning("sector members failed %s/%s: %s", sector_type, sector, e)
            codes = set()
        self._sector_members_cache[key] = codes
        time.sleep(0.08)
        return codes

    # ------------------------------------------------------------------
    # 规范化
    # ------------------------------------------------------------------
    def _normalize_spot(self, df: pd.DataFrame) -> pd.DataFrame:
        code_col = _first_col(df, ["代码", "股票代码", "code"])
        name_col = _first_col(df, ["名称", "股票简称", "name"])
        close_col = _first_col(df, ["最新价", "收盘", "close"])
        pct_col = _first_col(df, ["涨跌幅", "涨幅", "pct_change"])
        amount_col = _first_col(df, ["成交额", "amount"])
        vol_ratio_col = _first_col(df, ["量比", "vol_ratio"])
        turnover_col = _first_col(df, ["换手率", "turnover"])

        out = pd.DataFrame({
            "code": df[code_col].map(_norm_code),
            "name": df[name_col].astype(str) if name_col else "",
            "close": df[close_col].map(_num) if close_col else np.nan,
            "pct_change": df[pct_col].map(_num) if pct_col else 0.0,
            "amount": df[amount_col].map(_num) if amount_col else 0.0,
            "vol_ratio": df[vol_ratio_col].map(_num) if vol_ratio_col else 1.0,
            "turnover": df[turnover_col].map(_num) if turnover_col else 0.0,
        })
        out = out[~out["name"].str.contains("ST|退", regex=True, na=False)]
        out = out[out["code"].str.len() == 6]
        if self.account_mode == "normal":
            out = out[out["code"].map(self._is_normal_account_stock)]
        out = out[out["close"] > 0]
        return out.reset_index(drop=True)

    @staticmethod
    def _is_normal_account_stock(code: str) -> bool:
        """
        普通 A 股账户默认可交易范围：沪深主板。
        排除科创板(688/689)、创业板(300/301)、北交所/新三板常见 8/4/9 开头等。
        """
        code = str(code).zfill(6)
        return code.startswith(("600", "601", "603", "605", "000", "001", "002"))

    def _normalize_sector_flow(self, df: pd.DataFrame, sector_type: str) -> pd.DataFrame:
        name_col = _first_col(df, ["名称", "行业", "板块名称"])
        pct_col = _first_col(df, ["今日涨跌幅", "涨跌幅"])
        flow_col = _first_col(df, ["今日主力净流入-净额", "主力净流入-净额", "净流入", "今日净流入"])
        amount_col = _first_col(df, ["今日成交额", "成交额"])
        out = pd.DataFrame({
            "sector": df[name_col].astype(str),
            "sector_type": sector_type,
            "sector_pct": df[pct_col].map(_num) if pct_col else 0.0,
            "sector_flow": df[flow_col].map(_num) if flow_col else 0.0,
            "sector_amount": df[amount_col].map(_num) if amount_col else 0.0,
        })
        return out

    def _normalize_board(self, df: pd.DataFrame, sector_type: str) -> pd.DataFrame:
        name_col = _first_col(df, ["板块名称", "名称"])
        pct_col = _first_col(df, ["涨跌幅", "今日涨跌幅"])
        amount_col = _first_col(df, ["成交额"])
        up_col = _first_col(df, ["上涨家数"])
        down_col = _first_col(df, ["下跌家数"])
        leader_col = _first_col(df, ["领涨股票", "领涨股"])
        out = pd.DataFrame({
            "sector": df[name_col].astype(str),
            "sector_type": sector_type,
            "sector_pct_board": df[pct_col].map(_num) if pct_col else 0.0,
            "sector_amount_board": df[amount_col].map(_num) if amount_col else 0.0,
            "up_count": df[up_col].map(_num) if up_col else 0.0,
            "down_count": df[down_col].map(_num) if down_col else 0.0,
            "leader": df[leader_col].astype(str) if leader_col else "",
        })
        return out

    # ------------------------------------------------------------------
    # 策略逻辑
    # ------------------------------------------------------------------
    def rank_sectors(self, flow: pd.DataFrame, boards: pd.DataFrame) -> pd.DataFrame:
        if flow.empty and boards.empty:
            return pd.DataFrame()
        if flow.empty:
            df = boards.copy()
            df["sector_pct"] = 0.0
            df["sector_flow"] = 0.0
            df["sector_amount"] = df.get("sector_amount_board", 0.0)
        elif boards.empty:
            df = flow.copy()
            df["sector_pct_board"] = 0.0
            df["sector_amount_board"] = 0.0
            df["up_count"] = 0.0
            df["down_count"] = 0.0
        else:
            df = pd.merge(
                flow, boards,
                on=["sector", "sector_type"],
                how="outer",
            ).fillna(0)
        df["sector_pct"] = df["sector_pct"].where(df["sector_pct"] != 0, df["sector_pct_board"])
        df["sector_amount"] = df["sector_amount"].where(df["sector_amount"] != 0, df["sector_amount_board"])
        total = df["up_count"] + df["down_count"]
        df["up_ratio"] = np.where(total > 0, df["up_count"] / total, 0.5)
        df["hot_score"] = (
            df["sector_pct"].rank(pct=True) * 35 +
            df["sector_flow"].rank(pct=True) * 35 +
            df["sector_amount"].rank(pct=True) * 15 +
            df["up_ratio"].rank(pct=True) * 15
        )
        return df.sort_values("hot_score", ascending=False).reset_index(drop=True)

    def build_candidates(self, spot: pd.DataFrame, sectors: pd.DataFrame) -> pd.DataFrame:
        candidates = []
        if sectors.empty:
            df = spot[
                (spot["amount"] >= self.min_amount) &
                (spot["pct_change"] >= self.min_pct_chg) &
                (spot["pct_change"] <= self.max_pct_chg)
            ].copy()
            if df.empty:
                return df
            df["sector"] = "全市场活跃"
            df["sector_type"] = "fallback"
            df["sector_score"] = 50.0
            df["sector_pct"] = 0.0
            df["sector_flow"] = 0.0
            df["candidate_score"] = (
                df["amount"].rank(pct=True) * 45 +
                df["vol_ratio"].rank(pct=True) * 25 +
                df["pct_change"].rank(pct=True) * 25 +
                df["turnover"].rank(pct=True) * 5
            )
            return df.sort_values("candidate_score", ascending=False).head(self.max_candidates)

        top = sectors.head(self.top_sectors)
        for _, sec in top.iterrows():
            sector = sec["sector"]
            sector_type = sec["sector_type"]
            members = self.load_sector_members(sector, sector_type)
            if not members:
                continue
            part = spot[spot["code"].isin(members)].copy()
            if part.empty:
                continue
            part["sector"] = sector
            part["sector_type"] = sector_type
            part["sector_score"] = sec["hot_score"]
            part["sector_pct"] = sec["sector_pct"]
            part["sector_flow"] = sec["sector_flow"]
            candidates.append(part)
        if not candidates:
            return pd.DataFrame()
        df = pd.concat(candidates, ignore_index=True)
        df = df.drop_duplicates(subset=["code"], keep="first")
        df = df[
            (df["amount"] >= self.min_amount) &
            (df["pct_change"] >= self.min_pct_chg) &
            (df["pct_change"] <= self.max_pct_chg)
        ].copy()
        if df.empty:
            return df
        df["candidate_score"] = (
            df["sector_score"] * 0.45 +
            df["amount"].rank(pct=True) * 20 +
            df["vol_ratio"].rank(pct=True) * 15 +
            df["pct_change"].rank(pct=True) * 15 +
            df["turnover"].rank(pct=True) * 5
        )
        return df.sort_values("candidate_score", ascending=False).head(self.max_candidates)

    def refine_with_t0(self, candidates: pd.DataFrame) -> list[RadarSignal]:
        if candidates.empty:
            return []
        from src.t0_predictor import T0Predictor

        signals = []
        for _, row in candidates.head(self.t0_limit).iterrows():
            code = str(row["code"]).zfill(6)
            try:
                t0 = T0Predictor(lookback_days=60)
                r = t0.predict(code)
                sig = r.get("signal", "HOLD")
                score = _num(r.get("score_normalized"), 0)
                strong = sig in ("STRONG BUY", "BUY") and score >= 0.12
                if strong:
                    reason = (
                        f"{row['sector']}板块热度{row['sector_score']:.0f}; "
                        f"个股涨幅{row['pct_change']:.2f}%; 量比{row['vol_ratio']:.2f}; "
                        f"T+0={sig}/{score:+.2f}"
                    )
                    signals.append(RadarSignal(
                        code=code,
                        name=str(row.get("name", code)),
                        sector=str(row["sector"]),
                        sector_type=str(row["sector_type"]),
                        radar_score=float(row["candidate_score"]),
                        reason=reason,
                        close=float(row["close"]),
                        pct_change=float(row["pct_change"]),
                        amount=float(row["amount"]),
                        fund_flow=float(row.get("sector_flow", 0)),
                        t0_signal=sig,
                        t0_score=score,
                        t0_direction=r.get("direction"),
                        t0_time=r.get("datetime"),
                    ))
            except Exception as e:
                log.warning("T0 refine failed %s: %s", code, e)
            time.sleep(0.2)
        return signals

    def scan(self) -> dict:
        started = datetime.now()
        spot = self.load_spot()
        sectors = self.rank_sectors(self.load_sector_flow(), self.load_sector_boards())
        candidates = self.build_candidates(spot, sectors)
        signals = self.refine_with_t0(candidates)
        return {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "elapsed_seconds": round((datetime.now() - started).total_seconds(), 2),
            "top_sectors": sectors.head(self.top_sectors).to_dict("records") if not sectors.empty else [],
            "candidates": candidates.head(self.max_candidates).to_dict("records") if not candidates.empty else [],
            "signals": [s.to_dict() for s in signals],
        }


def print_report(result: dict):
    print("=" * 60)
    print(f"Market Radar {result['created_at']} elapsed={result['elapsed_seconds']}s")
    print("=" * 60)
    print("Top sectors:")
    for s in result.get("top_sectors", [])[:5]:
        print(f"  {s.get('sector_type')} {s.get('sector')} score={s.get('hot_score', 0):.1f} "
              f"pct={s.get('sector_pct', 0):+.2f} flow={s.get('sector_flow', 0):.0f}")
    print("Signals:")
    for s in result.get("signals", []):
        print(f"  {s['code']} {s['name']} {s['t0_signal']} {s['reason']}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    radar = MarketRadar()
    print_report(radar.scan())
