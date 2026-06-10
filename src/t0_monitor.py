# -*- coding: utf-8 -*-
"""
T+0 监控引擎
============
设定关注股票池，每 5 分钟扫描一次，触发关键节点时推送飞书警报。

触发规则（任一满足即推送）：
  - RSI 超卖 (<22) 或超买 (>78)      → 反转信号
  - MACD 金叉/死叉                   → 动量转折
  - 放量 (>3倍) 上涨或下跌            → 资金异动
  - VWAP 偏离 >3%                    → 日内极端位置
  - 日内高低突破                      → 趋势确认
  - 连涨/连跌 >=6 根 K 线             → 超买超卖

用法：
  python src/t0_monitor.py            → 启动监控（使用默认股票池）
  python src/t0_monitor.py 600105 000001  → 监控指定股票
"""

import os
import sys
import json
import time
import logging
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("NO_PROXY", "*")
os.environ.setdefault("no_proxy", "*")

from src.t0_predictor import T0Predictor

# ---- .env ----
def _load():
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())
_load()

WEBHOOK = os.environ.get("FEISHU_WEBHOOK", "")
KNOWN_CHAT = os.environ.get("FEISHU_CHAT_ID", "")
APP_ID = os.environ.get("FEISHU_APP_ID", "")
APP_SECRET = os.environ.get("FEISHU_APP_SECRET", "")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("t0_monitor")

# ---- 默认关注股池 ----
DEFAULT_WATCHLIST = [
    "600105",  # 永鼎股份
    "000001",  # 平安银行
    "600519",  # 贵州茅台
]

# 监控间隔（秒）
SCAN_INTERVAL = 300  # 5 分钟

# 已触发的信号（防止重复推送同一根 K 线的信号）
_triggered = {}  # {code: set of (datetime, rule_name)}


# ================================================================
# 触发规则
# ================================================================
def check_triggers(t0: T0Predictor) -> list:
    """扫描最新 K 线，返回触发的规则列表。"""
    if t0.df is None or len(t0.df) < 30:
        return []

    code = t0.symbol
    latest = t0.df.iloc[-1]
    prev = t0.df.iloc[-2]
    now_str = str(latest["datetime"])

    # 去重
    key = (code, now_str)
    if key not in _triggered:
        _triggered[key] = set()
    fired = _triggered[key]

    triggers = []

    # 1. RSI 极端值
    rsi = latest.get("rsi", 50)
    if rsi < 22 and "rsi_low" not in fired:
        triggers.append({
            "type": "rsi_low", "level": "warning",
            "title": f"RSI 超卖 ({rsi:.0f})",
            "desc": f"RSI 跌至 {rsi:.0f}，处于严重超卖区域，关注反弹机会",
            "action": "可考虑轻仓试多，设好止损",
        })
        fired.add("rsi_low")
    elif rsi > 78 and "rsi_high" not in fired:
        triggers.append({
            "type": "rsi_high", "level": "danger",
            "title": f"RSI 超买 ({rsi:.0f})",
            "desc": f"RSI 升至 {rsi:.0f}，处于严重超买区域，注意回落风险",
            "action": "建议减仓或设止盈，不宜追高",
        })
        fired.add("rsi_high")

    # 2. MACD 金叉/死叉
    macd_diff = latest.get("macd_diff", 0)
    prev_diff = prev.get("macd_diff", 0)
    if macd_diff > 0 and prev_diff <= 0 and "macd_golden" not in fired:
        triggers.append({
            "type": "macd_golden", "level": "info",
            "title": "MACD 金叉",
            "desc": "MACD 上穿信号线，短期动量转多",
            "action": "可适量参与，关注后续放量确认",
        })
        fired.add("macd_golden")
    elif macd_diff < 0 and prev_diff >= 0 and "macd_dead" not in fired:
        triggers.append({
            "type": "macd_dead", "level": "warning",
            "title": "MACD 死叉",
            "desc": "MACD 下穿信号线，短期动量转空",
            "action": "建议减仓观望，等待回稳信号",
        })
        fired.add("macd_dead")

    # 3. 成交量异动
    vr = latest.get("vol_ratio", 1)
    close = latest["close"]
    ema12 = latest.get("ema12", close)
    if vr > 3.0 and "volume_spike" not in fired:
        direction = "放量上涨" if close > ema12 else "放量下跌"
        triggers.append({
            "type": "volume_spike", "level": "warning",
            "title": f"成交量异动 ({vr:.1f}x)",
            "desc": f"成交量放大至均量的 {vr:.1f} 倍，{direction}",
            "action": "放量突破可追，放量下跌宜跑" if close > ema12 else "警惕出货，不建议抄底",
        })
        fired.add("volume_spike")

    # 4. VWAP 极端偏离
    bias = latest.get("vwap_bias", 0)
    if bias > 0.035 and "vwap_high" not in fired:
        triggers.append({
            "type": "vwap_high", "level": "info",
            "title": f"VWAP 高位偏离 ({bias:.1%})",
            "desc": f"价格高于日内均价 {bias:.1%}，处于相对高位",
            "action": "短线可考虑 T+0 卖出",
        })
        fired.add("vwap_high")
    elif bias < -0.035 and "vwap_low" not in fired:
        triggers.append({
            "type": "vwap_low", "level": "info",
            "title": f"VWAP 低位偏离 ({bias:.1%})",
            "desc": f"价格低于日内均价 {abs(bias):.1%}，处于相对低位",
            "action": "短线可考虑 T+0 买入",
        })
        fired.add("vwap_low")

    # 5. 连涨/连跌超限
    cup = latest.get("streak_up", 0)
    cdown = latest.get("streak_down", 0)
    if cup >= 6 and "streak_up" not in fired:
        triggers.append({
            "type": "streak_up", "level": "warning",
            "title": f"连续 {cup} 根阳线",
            "desc": f"已连续 {cup} 根 K 线上涨，短期超买",
            "action": "追高风险加大，建议等待回调",
        })
        fired.add("streak_up")
    elif cdown >= 6 and "streak_down" not in fired:
        triggers.append({
            "type": "streak_down", "level": "info",
            "title": f"连续 {cdown} 根阴线",
            "desc": f"已连续 {cdown} 根 K 线下跌，短期超卖",
            "action": "关注超跌反弹机会，可轻仓试探",
        })
        fired.add("streak_down")

    # 6. 日内位置（开盘价附近 = 可试仓）
    ipos = latest.get("day_pos", 0.5)
    if ipos < 0.12 and "day_low_zone" not in fired:
        triggers.append({
            "type": "day_low_zone", "level": "info",
            "title": "接近日内低点",
            "desc": f"价格位于日内低点区域（{ipos:.0%}），有支撑",
            "action": "日内交易可考虑在此区域建仓",
        })
        fired.add("day_low_zone")
    elif ipos > 0.88 and "day_high_zone" not in fired:
        triggers.append({
            "type": "day_high_zone", "level": "info",
            "title": "接近日内高点",
            "desc": f"价格位于日内高点区域（{ipos:.0%}），有压力",
            "action": "日内交易可考虑在此区域止盈",
        })
        fired.add("day_high_zone")

    # 清理旧 key
    if len(_triggered) > 500:
        for k in list(_triggered.keys()):
            if k[0] != code:
                del _triggered[k]

    return triggers


# ================================================================
# 推送
# ================================================================
def send_alert(code: str, trigger: dict, info: dict):
    """推送警报卡片到飞书群。"""
    color = {"danger": "red", "warning": "yellow", "info": "blue"}.get(trigger["level"], "blue")
    emoji = {"danger": "🔴", "warning": "🟡", "info": "🔵"}.get(trigger["level"], "⚪")

    card = json.dumps({
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {"tag": "plain_text", "content": f"{emoji} {code} {trigger['title']}"},
            "template": color,
        },
        "elements": [
            {"tag": "div", "text": {"tag": "lark_md",
                "content": f"**{trigger['desc']}**"}},
            {"tag": "hr"},
            {"tag": "div", "fields": [
                {"is_short": True, "text": {"tag": "lark_md",
                    "content": f"**💰 现价**\n{info.get('close','-')}"}},
                {"is_short": True, "text": {"tag": "lark_md",
                    "content": f"**📊 RSI**\n{info.get('rsi','-')}"}},
            ]},
            {"tag": "hr"},
            {"tag": "div", "text": {"tag": "lark_md",
                "content": f"**💡 操作建议**\n{trigger['action']}"}},
            {"tag": "note", "elements": [{"tag": "plain_text",
                "content": f"⏰ {info.get('datetime','-')} | T+0 Monitor"}]},
        ],
    }, ensure_ascii=False)

    # 通过 webhook 推送
    sent = False
    if WEBHOOK:
        try:
            requests.post(WEBHOOK, json={"msg_type": "interactive", "content": card}, timeout=10)
            sent = True
        except Exception as e:
            log.error(f"Webhook send fail: {e}")

    # 通过 API 推送
    if APP_ID and APP_SECRET and KNOWN_CHAT:
        try:
            r = requests.post(
                "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal",
                json={"app_id": APP_ID, "app_secret": APP_SECRET}, timeout=10)
            token = r.json()["tenant_access_token"]
            requests.post(
                f"https://open.feishu.cn/open-apis/im/v1/messages?receive_id_type=chat_id&receive_id={KNOWN_CHAT}",
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                json={"msg_type": "interactive", "content": card, "receive_id": KNOWN_CHAT},
                timeout=10)
            sent = True
        except Exception as e:
            log.error(f"API send fail: {e}")
    if not sent:
        log.warning("No Feishu target configured; set FEISHU_WEBHOOK or FEISHU_CHAT_ID")


# ================================================================
# 主循环
# ================================================================
def scan_stock(code: str):
    """扫描单只股票。"""
    try:
        t0 = T0Predictor()
        t0.load_data(code)
        t0.compute_all()

        triggers = check_triggers(t0)
        if triggers:
            latest = t0.df.iloc[-1]
            info = {
                "close": latest["close"],
                "rsi": f"{latest.get('rsi', 0):.0f}",
                "datetime": str(latest["datetime"]),
            }
            for tr in triggers:
                log.info(f"[ALERT] {code} {tr['title']}: {tr['desc']}")
                send_alert(code, tr, info)
        else:
            log.info(f"[OK] {code} - no triggers")
    except Exception as e:
        log.error(f"Scan {code} error: {e}")


def run_monitor(watchlist: list):
    """启动监控主循环。"""
    log.info(f"Monitor started: {len(watchlist)} stocks, interval={SCAN_INTERVAL}s")
    log.info(f"Watchlist: {watchlist}")

    # 只在交易时段运行
    def is_trading_time():
        now = datetime.now()
        if now.weekday() >= 5:  # 周末
            return False
        t = now.time()
        morning = (datetime.strptime("09:30", "%H:%M").time() <= t <= datetime.strptime("11:30", "%H:%M").time())
        afternoon = (datetime.strptime("13:00", "%H:%M").time() <= t <= datetime.strptime("15:00", "%H:%M").time())
        return morning or afternoon

    try:
        while True:
            if is_trading_time():
                # 并行扫描，最多 3 只同时进行
                with ThreadPoolExecutor(max_workers=min(3, len(watchlist))) as pool:
                    futures = {pool.submit(scan_stock, c): c for c in watchlist}
                    for f in as_completed(futures):
                        c = futures[f]
                        try:
                            f.result()
                        except Exception as e:
                            log.error(f"Parallel scan {c} error: {e}")
            else:
                log.info("非交易时段，休眠 5 分钟...")
            time.sleep(SCAN_INTERVAL)
    except KeyboardInterrupt:
        log.info("Monitor stopped")


# ================================================================
# 启动
# ================================================================
if __name__ == "__main__":
    import sys
    watchlist = sys.argv[1:] if len(sys.argv) > 1 else DEFAULT_WATCHLIST
    watchlist = [c.strip().zfill(6) for c in watchlist]

    print("=" * 50)
    print("  T+0 Stock Monitor")
    print("=" * 50)
    print(f"  Watchlist: {watchlist}")
    print(f"  Interval : {SCAN_INTERVAL}s")
    print(f"  Webhook  : {'OK' if WEBHOOK else 'Not set'}")
    print("=" * 50)
    print()

    run_monitor(watchlist)
