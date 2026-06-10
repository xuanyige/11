# -*- coding: utf-8 -*-
"""
新闻情绪因子引擎
=================
从开源接口获取个股相关新闻，关键词匹配计算每日情绪得分。
不依赖外部 NLP API，纯本地运行。

情绪得分: [-1, +1]，正值看多，负值看空。
"""

import re
import time
import numpy as np
import pandas as pd
from collections import Counter

# ---- 中文金融情绪词典 ----
POSITIVE_WORDS = [
    "增长", "突破", "利好", "大涨", "盈利", "中标", "签约", "涨停",
    "扭亏", "预增", "分红", "回购", "增持", "升级", "创新高",
    "扩产", "订单", "量产", "获批", "上市", "翻倍", "超预期",
    "业绩预喜", "产能释放", "技术突破", "市场份额", "新客户",
    "战略合作", "资金流入", "北向资金", "机构调研", "评级上调",
    "高增长", "订单饱满", "供不应求", "产能利用率", "项目落地",
]

NEGATIVE_WORDS = [
    "下跌", "亏损", "风险", "减持", "跌停", "处罚", "诉讼",
    "预亏", "爆雷", "违约", "停产", "退市", "暴跌", "减值",
    "商誉减值", "业绩变脸", "债务逾期", "冻结", "质押",
    "监管函", "问询函", "警示函", "立案", "调查", "整改",
    "资金流出", "评级下调", "股东减持", "套现", "跑路",
    "裁员", "关停", "限产", "供需失衡", "成本上升",
]


def score_headline(text: str) -> float:
    """对单条标题打分: [-1, 1]"""
    if not isinstance(text, str):
        return 0.0
    pos = sum(1 for w in POSITIVE_WORDS if w in text)
    neg = sum(1 for w in NEGATIVE_WORDS if w in text)
    total = pos + neg
    if total == 0:
        return 0.0
    return (pos - neg) / total


def get_stock_news(code: str, name: str = "", max_pages: int = 3) -> pd.DataFrame:
    """
    获取个股相关新闻。
    通过东方财富新闻搜索接口获取。
    """
    import requests

    all_items = []
    search_term = code if not name else f"{name}"

    for page in range(1, max_pages + 1):
        try:
            url = "https://searchapi.eastmoney.com/bussiness/Web/GetCMSSearchResult"
            params = {
                "type": "8196",
                "pageindex": page,
                "pagesize": 20,
                "keyword": search_term,
                "name": "zixun",
            }
            r = requests.get(url, params=params, timeout=10,
                           headers={"User-Agent": "Mozilla/5.0"})
            data = r.json()
            items = (data.get("Data") or []) if isinstance(data, dict) else []
            if not items:
                break
            for it in items:
                title = it.get("Title", "")
                pub_time = it.get("ShowTime", "")
                if title:
                    all_items.append({"title": title, "time": pub_time})
            time.sleep(0.3)
        except Exception:
            break

    if not all_items:
        # 回退：用 akshare 市场新闻，按代码过滤
        try:
            import akshare as ak
            df = ak.stock_news_main_cx()
            df = df[df["summary"].str.contains(code[:4], na=False)]
            for _, row in df.iterrows():
                all_items.append({"title": str(row["summary"]), "time": ""})
        except Exception:
            pass

    return pd.DataFrame(all_items)


def compute_daily_sentiment(code: str, name: str = "", lookback_days: int = 180) -> pd.Series:
    """
    计算个股每日情绪得分。
    返回: Series (date → sentiment_score)
    """
    print(f"[情绪] 获取 {code} 新闻...")
    news = get_stock_news(code, name)

    if news.empty:
        print(f"  -> 无新闻数据")
        return pd.Series(dtype=float)

    # 逐条打分
    news["score"] = news["title"].apply(score_headline)
    news = news[news["score"] != 0]

    if news.empty:
        return pd.Series(dtype=float)

    # 解析时间
    news["date"] = pd.NaT
    for fmt in ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%Y/%m/%d"]:
        mask = news["date"].isna()
        if mask.any():
            news.loc[mask, "date"] = pd.to_datetime(
                news.loc[mask, "time"], format=fmt, errors="coerce")
    news["date"] = news["date"].dt.date
    news = news.dropna(subset=["date"])

    # 按日聚合
    daily = news.groupby("date")["score"].agg(["mean", "count"])
    daily["weighted"] = daily["mean"] * np.log1p(daily["count"])  # 新闻越多权重越大
    daily["weighted"] = daily["weighted"].clip(-2, 2)

    print(f"  -> {len(daily)} 天有新闻情绪数据, "
          f"正{t(daily['weighted'] > 0)}, 负{t(daily['weighted'] < 0)}")

    return daily["weighted"]


# ================================================================
# 测试
# ================================================================
if __name__ == "__main__":
    for code in ["600105", "603308"]:
        print(f"\n===== {code} =====")
        s = compute_daily_sentiment(code)
        if not s.empty:
            print(f"  最近 5 天: {s.tail(5).to_dict()}")
            print(f"  均值: {s.mean():.3f}, 标准差: {s.std():.3f}")
