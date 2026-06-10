"""
数据获取模块
============
从 AkShare 获取沪深300成分股的日线行情、基础财务数据和技术指标。
支持多数据源：腾讯 (默认) / 东方财富 (备选)。
"""

import os
import time
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import numpy as np
from datetime import datetime

# NO_PROXY 已移除，改用系统代理（飞书+腾讯需要代理）

import akshare as ak
from tqdm import tqdm

try:
    import ta
    HAS_TA = True
except ImportError:
    HAS_TA = False


def code_to_tx_symbol(code: str) -> str:
    """将 6 位股票代码转换为腾讯行情代码格式 (sz000001 / sh600000)。"""
    code = str(code).strip().zfill(6)
    if code.startswith(("0", "2", "3")):
        return f"sz{code}"
    elif code.startswith(("6", "9")):
        return f"sh{code}"
    else:
        # 兜底：从 exchange 字段判断（调用方传入）
        raise ValueError(f"无法判断 {code} 的交易所，请手动指定。")


class DataLoader:
    """负责从 AkShare 下载并清洗沪深300成分股的行情与因子数据。"""

    def __init__(self, start_date="20200101", end_date=None, adjust="qfq",
                 source="tx", include_fundamentals: bool = False,
                 max_workers: int = None, request_pause: float = 0.05):
        """
        source: "tx" (腾讯, 默认) 或 "em" (东方财富)
        """
        self.start_date = start_date
        self.end_date = end_date or datetime.now().strftime("%Y%m%d")
        self.adjust = adjust if adjust else ""
        self.source = source
        self.include_fundamentals = include_fundamentals
        self.max_workers = max_workers or int(os.getenv("DATA_DOWNLOAD_WORKERS", "6"))
        self.request_pause = request_pause

    # ================================================================
    # 1. 获取成分股列表
    # ================================================================
    def get_csi300_constituents(self) -> pd.DataFrame:
        """获取沪深300成分股。"""
        return self._get_index_constituents("000300", "沪深300")

    def get_csi500_constituents(self) -> pd.DataFrame:
        """获取中证500成分股。"""
        return self._get_index_constituents("000905", "中证500")

    def get_csi800_constituents(self) -> pd.DataFrame:
        """
        获取中证800成分股（沪深300 + 中证500）。
        相比单独使用沪深300，中证800稀释了幸存者偏差——
        历史回测时不会因为"今天还在300里的股票过去两年没暴雷"而产生未来函数。
        """
        print("[INFO] 获取中证800成分股 (沪深300+中证500)...")
        csi300 = self.get_csi300_constituents()
        csi500 = self.get_csi500_constituents()
        # 去重合并
        combined = pd.concat([csi300, csi500], ignore_index=True)
        combined = combined.drop_duplicates(subset=["code"]).reset_index(drop=True)
        print(f"  -> 中证800: {len(combined)} 只成分股 (300: {len(csi300)}, 500: {len(csi500)})")
        return combined

    @staticmethod
    def _get_index_constituents(symbol: str, name: str = "") -> pd.DataFrame:
        print(f"[INFO] 获取{name or symbol}成分股列表...")
        import akshare as ak
        df = ak.index_stock_cons_csindex(symbol=symbol)
        df = df.rename(columns={
            "成分券代码": "code",
            "成分券名称": "name",
            "交易所": "exchange",
        })
        df["code"] = df["code"].astype(str).str.strip().str.zfill(6)
        df["tx_symbol"] = df["code"].apply(DataLoader._to_tx_symbol)
        print(f"  -> 共获取 {len(df)} 只成分股")
        return df

    @staticmethod
    def _to_tx_symbol(code: str) -> str:
        code = str(code).strip().zfill(6)
        if code.startswith(("0", "2", "3")):
            return f"sz{code}"
        return f"sh{code}"

    # ================================================================
    # 2. 下载单只股票日线行情
    # ================================================================
    def _download_tx(self, tx_symbol: str) -> pd.DataFrame:
        """腾讯数据源：日线 OHLC + 成交量(手)。"""
        for attempt in range(3):
            try:
                df = ak.stock_zh_a_hist_tx(
                    symbol=tx_symbol,
                    start_date=self.start_date,
                    end_date=self.end_date,
                    adjust=self.adjust,
                    timeout=15,
                )
                if df is None or df.empty:
                    return pd.DataFrame()

                df = df.rename(columns={
                    "date": "date",
                    "open": "open",
                    "close": "close",
                    "high": "high",
                    "low": "low",
                    "amount": "volume",
                })
                # 从 OHLC 计算衍生字段
                df["pct_change"] = df["close"].pct_change() * 100
                df["change"] = df["close"].diff()
                df["amplitude"] = (df["high"] - df["low"]) / df["low"] * 100
                df["turnover"] = np.nan  # 腾讯接口无换手率

                df["date"] = pd.to_datetime(df["date"])
                df = df.sort_values("date").reset_index(drop=True)
                return df
            except Exception as e:
                if attempt < 2:
                    time.sleep(2 ** attempt)
                else:
                    print(f"  [WARN] 腾讯源下载 {tx_symbol} 失败: {e}")
                    return pd.DataFrame()
        return pd.DataFrame()

    def _download_em(self, symbol: str) -> pd.DataFrame:
        """东方财富数据源：日线 OHLCV + 换手率。"""
        for attempt in range(3):
            try:
                df = ak.stock_zh_a_hist(
                    symbol=symbol,
                    period="daily",
                    start_date=self.start_date,
                    end_date=self.end_date,
                    adjust=self.adjust,
                )
                if df is None or df.empty:
                    return pd.DataFrame()
                df = df.rename(columns={
                    "日期": "date", "股票名称": "name",
                    "开盘": "open", "收盘": "close",
                    "最高": "high", "最低": "low",
                    "成交量": "volume", "成交额": "amount",
                    "振幅": "amplitude", "涨跌幅": "pct_change",
                    "涨跌额": "change", "换手率": "turnover",
                })
                df["date"] = pd.to_datetime(df["date"])
                df = df.sort_values("date").reset_index(drop=True)
                return df
            except Exception as e:
                if attempt < 2:
                    time.sleep(2 ** attempt)
                else:
                    print(f"  [WARN] 东方财富源下载 {symbol} 失败: {e}")
                    return pd.DataFrame()
        return pd.DataFrame()

    def download_daily_data(self, code: str, tx_symbol: str = None) -> pd.DataFrame:
        """根据 self.source 选择数据源下载单只股票数据。"""
        if self.source == "tx":
            sym = tx_symbol or self._to_tx_symbol(code)
            df = self._download_tx(sym)
        else:
            df = self._download_em(code)

        if not df.empty:
            df["code"] = code
        return df

    # ================================================================
    # 3. 批量下载
    # ================================================================
    def _download_one_row(self, row: pd.Series):
        code = row["code"]
        tx_symbol = row.get("tx_symbol", None)
        df = self.download_daily_data(code, tx_symbol)
        if self.request_pause > 0:
            time.sleep(self.request_pause)
        return code, df

    def download_all_stocks(self, constituents: pd.DataFrame) -> pd.DataFrame:
        print(f"[INFO] 批量下载 {len(constituents)} 只股票的日线数据 "
              f"(source={self.source}, workers={self.max_workers})...")
        all_data = []
        failed_codes = []

        rows = [row for _, row in constituents.iterrows()]
        if self.max_workers <= 1:
            iterator = (self._download_one_row(row) for row in rows)
            for code, df in tqdm(iterator, total=len(rows), desc="下载进度"):
                if df.empty:
                    failed_codes.append(code)
                else:
                    all_data.append(df)
        else:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futures = [pool.submit(self._download_one_row, row) for row in rows]
                for future in tqdm(as_completed(futures), total=len(futures), desc="下载进度"):
                    try:
                        code, df = future.result()
                    except Exception as e:
                        code, df = "UNKNOWN", pd.DataFrame()
                        print(f"  [WARN] 下载任务异常: {e}")
                    if df.empty:
                        failed_codes.append(code)
                    else:
                        all_data.append(df)

        if not all_data:
            raise RuntimeError("所有股票数据下载失败，请检查网络或切换数据源。")

        if failed_codes:
            print(f"  [WARN] {len(failed_codes)} 只股票下载失败: {failed_codes[:10]}...")
            from config.settings import DATA_RAW_DIR
            os.makedirs(DATA_RAW_DIR, exist_ok=True)
            failed_path = os.path.join(DATA_RAW_DIR, "failed_codes.json")
            with open(failed_path, "w", encoding="utf-8") as f:
                json.dump({
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "source": self.source,
                    "start_date": self.start_date,
                    "end_date": self.end_date,
                    "failed_codes": failed_codes,
                }, f, ensure_ascii=False, indent=2)
            print(f"  -> 失败清单已保存: {failed_path}")

        combined = pd.concat(all_data, ignore_index=True)
        print(f"  -> 合并后数据维度: {combined.shape}")
        return combined

    # ================================================================
    # 4. 计算技术指标
    # ================================================================
    @staticmethod
    def compute_technical_factors(df: pd.DataFrame) -> pd.DataFrame:
        if not HAS_TA:
            print("[WARN] ta 库未安装，跳过技术指标计算。")
            return df

        print("[INFO] 计算技术指标 MACD / RSI / EMA / VolumeRatio ...")
        result_list = []

        for code, group in tqdm(df.groupby("code"), desc="计算技术指标"):
            group = group.sort_values("date").reset_index(drop=True)
            close = group["close"]
            volume = group["volume"]

            # MACD (12, 26, 9)
            macd_indicator = ta.trend.MACD(close=close)
            group["macd"] = macd_indicator.macd()
            group["macd_signal"] = macd_indicator.macd_signal()
            group["macd_diff"] = macd_indicator.macd_diff()

            # RSI (14)
            group["rsi"] = ta.momentum.RSIIndicator(close=close, window=14).rsi()

            # EMA (12, 26, 50)
            group["ema_12"] = ta.trend.EMAIndicator(close=close, window=12).ema_indicator()
            group["ema_26"] = ta.trend.EMAIndicator(close=close, window=26).ema_indicator()
            group["ema_50"] = ta.trend.EMAIndicator(close=close, window=50).ema_indicator()
            # EMA 乖离率: (close - ema) / ema，衡量价格偏离均线程度
            group["ema_12_bias"] = (close - group["ema_12"]) / group["ema_12"]
            group["ema_26_bias"] = (close - group["ema_26"]) / group["ema_26"]
            group["ema_50_bias"] = (close - group["ema_50"]) / group["ema_50"]

            # 量比
            group["volume_ma5"] = volume.rolling(5).mean()
            group["volume_ratio"] = volume / group["volume_ma5"].replace(0, np.nan)

            result_list.append(group)

        return pd.concat(result_list, ignore_index=True)

    # ================================================================
    # 5. 主流程
    # ================================================================
    def run(self, stock_list: list = None, save_csv: bool = True) -> pd.DataFrame:
        # Step 1: 成分股（默认中证800，稀释幸存者偏差）
        if stock_list is None:
            constituents = self.get_csi800_constituents()
        else:
            constituents = pd.DataFrame({
                "code": [str(c).strip().zfill(6) for c in stock_list],
            })
            constituents["tx_symbol"] = constituents["code"].apply(self._to_tx_symbol)

        print(f"[INFO] 数据源: {self.source}, 股票数: {len(constituents)}, "
              f"时间: {self.start_date}~{self.end_date}")

        # Step 2: 下载日线
        df = self.download_all_stocks(constituents)

        # Step 3: 技术指标
        df = self.compute_technical_factors(df)

        # Step 3.5: 基本面因子需要按财报发布日期做 point-in-time 合并。
        # 当前接口只能取最新财报，默认禁用，避免把未来基本面灌进历史样本。
        if self.include_fundamentals:
            raise NotImplementedError(
                "include_fundamentals=True 暂不可用：当前 AkShare 基本面接口只能取最新财报，"
                "会造成历史样本未来函数。请实现按公告日 point-in-time 合并后再启用。"
            )
        else:
            print("[INFO] 跳过最新基本面合并，避免历史样本未来函数")

        # Step 4: 保存
        if save_csv:
            from config.settings import DATA_RAW_DIR
            os.makedirs(DATA_RAW_DIR, exist_ok=True)
            df["code"] = df["code"].astype(str).str.zfill(6)
            save_path = os.path.join(DATA_RAW_DIR, "csi300_daily_factors.csv")
            df.to_csv(save_path, index=False, encoding="utf-8-sig")
            print(f"[INFO] 数据已保存至: {save_path}")

        return df

    # ================================================================
    # 6. 基本面因子
    # ================================================================
    @staticmethod
    def fetch_fundamental(code: str) -> dict:
        """获取单只股票最新财报基本面数据。返回关键比率。"""
        try:
            import akshare as ak
            df = ak.stock_financial_abstract_ths(symbol=code, indicator="按报告期")
            if df is None or df.empty or len(df) < 2:
                return {}

            # 取最近两期（最新一期 + 去年同期）
            latest = df.iloc[-1]
            prev_year = df.iloc[-5] if len(df) >= 5 else df.iloc[0]

            def _val(row, *keys):
                for k in keys:
                    v = row.get(k, None)
                    if v is not None and v != "--" and v != "":
                        try:
                            f = float(str(v).replace(",", "").replace("%", ""))
                            return f
                        except (ValueError, TypeError):
                            continue
                return None

            # 关键字段（同花顺抽象可能有不同命名，做多键容错）
            revenue = _val(latest, "营业总收入", "营业总收入(元)")
            cost = _val(latest, "营业成本", "营业总成本(元)")
            rd = _val(latest, "研发费用", "研发费用(元)")
            net_profit = _val(latest, "净利润", "净利润(元)")

            prev_revenue = _val(prev_year, "营业总收入", "营业总收入(元)")
            prev_np = _val(prev_year, "净利润", "净利润(元)")

            result = {}
            if revenue and revenue > 0:
                if rd and rd > 0:
                    result["rd_rate"] = rd / revenue
                if cost and cost > 0:
                    result["gross_margin"] = (revenue - cost) / revenue
                if net_profit and net_profit > 0:
                    result["net_margin"] = net_profit / revenue
                if prev_revenue and prev_revenue > 0:
                    result["revenue_yoy"] = (revenue - prev_revenue) / prev_revenue
                if prev_np and prev_np > 0 and net_profit and net_profit > 0:
                    result["profit_yoy"] = (net_profit - prev_np) / abs(prev_np)

            # 资本开支（购建固定资产支付现金）→ 从现金流量表近似
            capex = _val(latest, "购建固定资产、无形资产和其他长期资产支付的现金",
                         "购建固定资产、无形资产和其他长期资产所支付的现金(元)")
            if capex and revenue and revenue > 0:
                result["capex_ratio"] = capex / revenue

            return result
        except Exception as e:
            return {}

    @staticmethod
    def merge_fundamentals(df: pd.DataFrame, stock_list: list) -> pd.DataFrame:
        """
        合并基本面因子到日线数据。
        季度数据按发布日期向前填充，直到下一份财报。
        """
        print("[INFO] 获取基本面因子 (研发率/毛利率/资本开支率)...")
        fund_data = {}
        succeeded = 0

        for code in stock_list:
            fd = DataLoader.fetch_fundamental(code)
            if fd:
                fund_data[code] = fd
                succeeded += 1
            time.sleep(0.3)

        if not fund_data:
            print("  [WARN] 未获取到任何基本面数据")
            return df

        print(f"  -> 成功获取 {succeeded}/{len(stock_list)} 只股票基本面数据")

        # 将基本面因子按股票合并到日线
        df = df.copy()
        for col in ["rd_rate", "gross_margin", "net_margin",
                     "revenue_yoy", "profit_yoy", "capex_ratio"]:
            df[col] = np.nan

        for code, fd in fund_data.items():
            mask = df["code"] == code
            for k, v in fd.items():
                if k in df.columns:
                    df.loc[mask, k] = v

        # 前向填充（季度数据固定不变直到下一期）
        for col in ["rd_rate", "gross_margin", "net_margin",
                     "revenue_yoy", "profit_yoy", "capex_ratio"]:
            df[col] = df.groupby("code")[col].transform(lambda s: s.ffill())

        # 全局均值填充剩余缺失
        for col in ["rd_rate", "gross_margin", "net_margin",
                     "revenue_yoy", "profit_yoy", "capex_ratio"]:
            if df[col].isnull().any():
                df[col] = df[col].fillna(df[col].mean())
                if df[col].isnull().all():
                    df[col] = df[col].fillna(0)

        df = df.dropna(subset=["rd_rate"])  # 彻底无数据的行丢弃
        print(f"  -> 基本面因子合并完成，数据维度: {df.shape}")
        return df


def quick_test(n_stocks: int = 5, source: str = "tx"):
    """快速测试：只下载前 N 只成分股。"""
    loader = DataLoader(source=source)
    constituents = loader.get_csi300_constituents()
    sample_codes = constituents["code"].head(n_stocks).tolist()
    print(f"[TEST] 数据源={source}, 测试股票: {sample_codes}")
    df = loader.run(stock_list=sample_codes)
    return df


if __name__ == "__main__":
    df = quick_test(5, source="tx")
    print(df.head(20))
    print(f"\n最终维度: {df.shape}")
    print(f"列名: {df.columns.tolist()}")
