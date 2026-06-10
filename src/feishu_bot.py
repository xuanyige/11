# -*- coding: utf-8 -*-
"""
飞书量化助手机器人 (轮询版)
============================
每 10 秒拉取飞书消息 → 发现股票代码 → 预测 → 回复卡片。
不需要 ngrok、不需要 WebSocket、不需要公网。

飞书平台只需：
  1. 机器人能力 + im:message 权限 + 发布应用
  2. 将机器人加入群聊 → @机器人 发 6 位股票代码
"""

import os
import sys
import json
import time
import re
import logging
import threading
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests
import pandas as pd
from src.stock_predictor import StockPredictor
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

APP_ID = os.environ.get("FEISHU_APP_ID", "")
APP_SECRET = os.environ.get("FEISHU_APP_SECRET", "")
API = "https://open.feishu.cn/open-apis"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("bot")

predictor = None
# 已知群聊 ID（避免代理断连时 chats API 超时）
KNOWN_CHAT_ID = os.environ.get("FEISHU_CHAT_ID", "")
seen_messages = set()       # 已处理消息 ID
_seen_order = []              # 插入顺序，用于 FIFO 淘汰
_SEEN_MAX = 50000             # 超过此数量淘汰最早的一半

# ---- 监控池 ----
WATCHLIST_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "data", "watchlist.json")
watchlist = []
watchlist_lock = threading.Lock()
monitor_running = True


def _daily_auto_backtest():
    """每天 15:05 自动回测监控池股票，更新 NN 权重。"""
    last_run_date = None
    while True:
        now = datetime.now()
        today = now.date()
        target = now.replace(hour=15, minute=5, second=0, microsecond=0)
        if now > target and last_run_date != today and now.weekday() < 5:
            with watchlist_lock:
                codes = list(watchlist)
            if codes:
                log.info(f"Auto backtest: {codes}")
                from src.stock_backtest import StockWalkForward
                from src.auto_tuner import get_tuner
                tuner = get_tuner()
                for c in codes:
                    try:
                        bt = StockWalkForward(c, train_window=500, test_window=20)
                        bt.run()
                        m = bt.metrics
                        tuner.auto_set_from_backtest(c, m["direction_accuracy"], m["rank_ic"])
                        log.info(f"  {c}: acc={m['direction_accuracy']:.1%} IC={m['rank_ic']:+.3f} NN={tuner.get_stock_nn_weight(c):.0%}")
                    except Exception as e:
                        log.error(f"  {c} backtest fail: {e}")
                tuner.tune()
            last_run_date = today
        time.sleep(60)  # 每分钟检查一次

_monitor_active = {}     # 当前活跃的触发类型: {code: set of rule_name}。条件持续满足时不再重复推送
MONITOR_INTERVAL = 300  # 5 分钟扫描间隔
RADAR_ENABLED = os.environ.get("RADAR_ENABLED", "1") != "0"
RADAR_INTERVAL = int(os.environ.get("RADAR_INTERVAL", str(MONITOR_INTERVAL)))
RADAR_COOLDOWN = int(os.environ.get("RADAR_ALERT_COOLDOWN", "1800"))
_radar_last_run = None
_radar_alerted = {}  # {code: last_timestamp}


def _load_watchlist():
    global watchlist
    try:
        if os.path.exists(WATCHLIST_FILE):
            with open(WATCHLIST_FILE, "r", encoding="utf-8") as f:
                watchlist = json.load(f)
            log.info(f"Loaded watchlist: {watchlist}")
    except Exception as e:
        log.warning(f"Load watchlist failed: {e}")


def _save_watchlist():
    try:
        os.makedirs(os.path.dirname(WATCHLIST_FILE), exist_ok=True)
        with open(WATCHLIST_FILE, "w", encoding="utf-8") as f:
            json.dump(watchlist, f, ensure_ascii=False, indent=2)
    except Exception as e:
        log.error(f"Save watchlist failed: {e}")


def _is_trading_time():
    now = datetime.now()
    if now.weekday() >= 5:
        return False
    t = now.time()
    morning_start = datetime.strptime("09:30", "%H:%M").time()
    morning_end = datetime.strptime("11:30", "%H:%M").time()
    afternoon_start = datetime.strptime("13:00", "%H:%M").time()
    afternoon_end = datetime.strptime("15:00", "%H:%M").time()
    return (morning_start <= t <= morning_end) or (afternoon_start <= t <= afternoon_end)


# ================================================================
# API helpers
# ================================================================
def _retry(func, *args, **kwargs):
    """带重试的 API 调用，抗网络抖动。"""
    for attempt in range(3):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            if attempt < 2:
                log.warning(f"Retry {attempt+1}: {e}")
                time.sleep(2)
            else:
                log.error(f"API fail after 3 retries: {e}")
                return None


def api_token():
    def _call():
        r = requests.post(f"{API}/auth/v3/tenant_access_token/internal",
                          json={"app_id": APP_ID, "app_secret": APP_SECRET}, timeout=10)
        d = r.json()
        if d.get("code") != 0:
            return None
        return d["tenant_access_token"]
    return _retry(_call)


def api_get(path, params=None):
    def _call():
        t = api_token()
        if not t: return None
        r = requests.get(f"{API}{path}", headers={"Authorization": f"Bearer {t}"},
                         params=params or {}, timeout=15)
        return r.json()
    return _retry(_call)


def api_post(path, body=None):
    def _call():
        t = api_token()
        if not t: return None
        r = requests.post(f"{API}{path}", headers={"Authorization": f"Bearer {t}",
                          "Content-Type": "application/json"}, json=body or {}, timeout=15)
        return r.json()
    return _retry(_call)


def api_reply(msg_id, content, msg_type="text"):
    return api_post(f"/im/v1/messages/{msg_id}/reply",
                    {"msg_type": msg_type, "content": content})


# ================================================================
# 预测
# ================================================================
def get_predictor():
    global predictor
    if predictor is None:
        log.info("Loading model...")
        predictor = StockPredictor()
        log.info("Model ready")
    return predictor


def do_predict(code):
    """日线中线预测。自动检测数据新鲜度，旧数据走实时下载。"""
    try:
        return get_predictor().predict(code)
    except Exception as e:
        return {"error": str(e), "code": code}


def do_t0_predict(code):
    """T+0 日内预测。神经网络自动融合（权重 30%）。"""
    try:
        t0 = T0Predictor(lookback_days=60)
        r = t0.predict(code)
        r["code"] = code
        return r
    except Exception as e:
        return {"error": str(e), "code": code}


def build_t0_card(r):
    """T+0 日内预测卡片。"""
    if "error" in r:
        return json.dumps({
            "config": {"wide_screen_mode": True},
            "header": {"title": {"tag": "plain_text", "content": "T+0 预测失败"}, "template": "red"},
            "elements": [{"tag": "div", "text": {"tag": "lark_md", "content": r["error"]}}],
        }, ensure_ascii=False)

    sig = r.get("signal", "HOLD")
    color = "green" if "BUY" in sig else ("red" if "SELL" in sig else "yellow")

    # 最近信号摘要
    sig_lines = []
    for s in r.get("signals", [])[-6:]:
        bar = "[+]" if s["score"] > 0.15 else ("[-]" if s["score"] < -0.15 else "[=]")
        sig_lines.append(f"{bar} **{s['time']}**  {s['close']:.2f}  _{s['score']:+.2f}_")

    # 评分明细
    detail_lines = []
    for k, v in r.get("scores_detail", {}).items():
        if abs(v) < 0.1: continue
        bar = "**" + "=" * abs(int(v * 5)) + "**" if abs(v) > 0.2 else ""
        sign = "+" if v > 0 else ""
        detail_lines.append(f"{sign}{v:.1f} {k} {bar}")

    flow = r.get("order_flow", {})
    flow_text = ""
    if flow.get("available"):
        flow_text = (
            f"**近似单数差** {flow.get('tick_count_diff', 0):+d} "
            f"({flow.get('tick_count_diff_ratio', 0):+.1%})\n"
            f"主动金额差 {flow.get('active_amount_diff_ratio', 0):+.1%} · "
            f"大单金额差 {flow.get('large_amount_diff_ratio', 0):+.1%}"
        )

    return json.dumps({
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {"tag": "plain_text", "content": f"⏱ {r['symbol']} T+0 日内预测"},
            "template": color,
        },
        "elements": [
            {"tag": "div", "fields": [
                {"is_short": True, "text": {"tag": "lark_md",
                    "content": f"**💰 最新价**\n{r.get('close','-')}"}},
                {"is_short": True, "text": {"tag": "lark_md",
                    "content": f"**⏰ 数据时间**\n{r.get('datetime','-').split(' ')[-1]}"}},
            ]},
            {"tag": "hr"},
            {"tag": "div", "fields": [
                {"is_short": True, "text": {"tag": "lark_md",
                    "content": f"**📊 RSI(14)**\n{r.get('rsi','-')}"}},
                {"is_short": True, "text": {"tag": "lark_md",
                    "content": f"**📈 日内位置**\n{r.get('intraday_pos','-')}"}},
            ]},
            {"tag": "hr"},
            {"tag": "div", "fields": [
                {"is_short": True, "text": {"tag": "lark_md",
                    "content": f"**🎯 综合信号**\n**{sig}**\n{r.get('direction','')}"}},
                {"is_short": True, "text": {"tag": "lark_md",
                    "content": f"**📐 VWAP偏离**\n{r.get('vwap_bias','-')}"}},
            ]},
            {"tag": "hr"},
            {"tag": "div", "text": {"tag": "lark_md",
                "content": "**因素评分**\n" + "\n".join(detail_lines[:8]) if detail_lines else "综合中性"}},
            {"tag": "div", "text": {"tag": "lark_md",
                "content": flow_text}} if flow_text else {"tag": "hr"},
            {"tag": "hr"},
            {"tag": "div", "text": {"tag": "lark_md",
                "content": "**最近信号**\n" + "\n".join(sig_lines) if sig_lines else ""}},
            {"tag": "note", "elements": [{"tag": "plain_text",
                "content": (f"规则得分: {r.get('score_total',0):+.1f}"
                           f"{' | NN概率: ' + str(round(r.get('neural_prob',0)*100)) + '%' if r.get('neural_prob') is not None else ''}"
                           f" | NN权重: {r.get('nn_weight', 30)*100:.0f}%"
                           f" | 60天5min+15min+30min")}]},
        ],
    }, ensure_ascii=False)


def build_card(r):
    if "error" in r:
        return json.dumps({
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": f"查询失败"},
                "template": "red",
            },
            "elements": [{"tag": "div", "text": {
                "tag": "lark_md",
                "content": f"**股票代码**: {r.get('code','-')}\n{r.get('error','')}"
            }}],
        }, ensure_ascii=False)

    sig = r.get("signal", "HOLD")
    score = r.get("score", 0)
    prob = r.get("prob_up", 0.5)
    rank = r.get("rank", 0)
    total = r.get("total_stocks", 0)
    pct = r.get("percentile", 0.5)
    close = r.get("close", "-")
    date = r.get("date", "-")
    code = r["code"]

    # 信号颜色和中文标签
    if "BUY++" in sig or "Strong Buy" in sig:
        color, signal_cn, emoji = "green", "强烈买入", "🔥"
        forecast = "模型强烈看多，建议重点关注"
    elif "BUY" in sig:
        color, signal_cn, emoji = "green", "买入", "📈"
        forecast = "模型看多，可考虑建仓"
    elif "SELL++" in sig:
        color, signal_cn, emoji = "red", "强烈卖出", "💥"
        forecast = "模型强烈看空，建议回避"
    elif "SELL" in sig:
        color, signal_cn, emoji = "red", "卖出", "📉"
        forecast = "模型看空，建议减仓"
    else:
        color, signal_cn, emoji = "yellow", "观望持有", "⏳"
        forecast = "信号中性，建议观望"

    # 排名进度条
    bar_total = 20
    bar_fill = max(1, int(pct * bar_total))
    bar = "█" * bar_fill + "░" * (bar_total - bar_fill)

    card = {
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {"tag": "plain_text", "content": f"{emoji} {code} 量化预测"},
            "template": color,
        },
        "elements": [
            # 第一行：预期收益 + 上涨概率
            {"tag": "div", "fields": [
                {"is_short": True, "text": {"tag": "lark_md",
                    "content": f"**📊 预期 5 日收益**\n{score:+.2%}"}},
                {"is_short": True, "text": {"tag": "lark_md",
                    "content": f"**🎯 上涨概率**\n{prob:.1%}"}},
            ]},
            {"tag": "hr"},

            # 排名可视化
            {"tag": "div", "text": {"tag": "lark_md",
                "content": f"**🏅 截面排名** 第 {rank}/{total} 名（前 {pct:.1%}）\n{bar}"}},
            {"tag": "hr"},

            # 信号 + 价格
            {"tag": "div", "fields": [
                {"is_short": True, "text": {"tag": "lark_md",
                    "content": f"**🎖 综合信号**\n{signal_cn}\n_{forecast}_"}},
                {"is_short": True, "text": {"tag": "lark_md",
                    "content": f"**💰 最新价格**\n¥ {close}\n"}},
            ]},
            {"tag": "hr"},

            # 底部信息
            {"tag": "note", "elements": [
                {"tag": "plain_text",
                 "content": f"数据日期: {date}  ·  XGBoost 双模型  ·  基于沪深300截面排名"},
            ]},
        ],
    }
    return json.dumps(card, ensure_ascii=False)


# ================================================================
# 监控扫描逻辑
# ================================================================
def _scan_one_stock(code: str):
    """扫描单只股票，仅在 T+0 预测出现强烈信号时推送告警。"""
    global _monitor_active

    try:
        t0 = T0Predictor(lookback_days=60)
        result = t0.predict(code)

        if "error" in result:
            log.warning(f"[MONITOR] {code} predict error: {result['error']}")
            return

        signal = result.get("signal", "HOLD")
        log.info(f"[MONITOR] {code} signal={signal} score={result.get('score_normalized', 0):+.2f}")

        # 只在强烈买入 / 强烈卖出时推送，且用状态机去重
        prev_signal = _monitor_active.get(code)

        if signal in ("STRONG BUY", "STRONG SELL"):
            if prev_signal != signal:
                _monitor_active[code] = signal
                _send_prediction_alert(result)
        else:
            if prev_signal is not None:
                # 信号减弱，清除状态，不推送
                log.info(f"[MONITOR] {code} signal weakened from {prev_signal} to {signal}, clearing")
                _monitor_active[code] = None

    except Exception as e:
        log.error(f"[MONITOR] Scan {code} error: {e}")


def _send_prediction_alert(result: dict):
    """推送 T+0 强烈信号告警卡片。"""
    code = result.get("symbol", "?")
    signal = result.get("signal", "HOLD")
    color = "green" if "BUY" in signal else "red"
    emoji = "🔥" if "BUY" in signal else "💥"

    # 评分明细
    detail_lines = []
    for k, v in result.get("scores_detail", {}).items():
        if abs(v) < 0.2:
            continue
        sign = "+" if v > 0 else ""
        detail_lines.append(f"{sign}{v:.1f} {k}")

    card = json.dumps({
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {"tag": "plain_text", "content": f"{emoji} 【{code}】{signal} 监控告警"},
            "template": color,
        },
        "elements": [
            {"tag": "div", "text": {"tag": "lark_md",
                "content": f"**{result.get('direction', signal)}**，综合得分 {result.get('score_normalized', 0):+.2f}"}},
            {"tag": "hr"},
            {"tag": "div", "fields": [
                {"is_short": True, "text": {"tag": "lark_md",
                    "content": f"**💰 最新价**\n{result.get('close', '-')}"}},
                {"is_short": True, "text": {"tag": "lark_md",
                    "content": f"**📊 RSI(14)**\n{result.get('rsi', '-')}"}},
            ]},
            {"tag": "hr"},
            {"tag": "div", "fields": [
                {"is_short": True, "text": {"tag": "lark_md",
                    "content": f"**📈 日内位置**\n{result.get('intraday_pos', '-')}"}},
                {"is_short": True, "text": {"tag": "lark_md",
                    "content": f"**📐 VWAP偏离**\n{result.get('vwap_bias', '-')}"}},
            ]},
            {"tag": "hr"},
            {"tag": "div", "text": {"tag": "lark_md",
                "content": "**主要因素**\n" + "\n".join(detail_lines[:8]) if detail_lines else "综合中性"}},
            {"tag": "note", "elements": [{"tag": "plain_text",
                "content": (f"⏰ {result.get('datetime', '-')}"
                           f"{' | NN: ' + str(round(result.get('neural_prob', 0) * 100)) + '%' if result.get('neural_prob') is not None else ''}"
                           f" | T+0 分钟级监控")}]},
        ],
    }, ensure_ascii=False)

    _send_alert_to_chats(code, card)


def _send_alert_to_chats(code: str, card: str):
    """推送告警卡片到所有已知群聊。"""
    # 通过 webhook 推送
    webhook = os.environ.get("FEISHU_WEBHOOK", "")
    if webhook:
        try:
            requests.post(webhook, json={"msg_type": "interactive", "content": card}, timeout=10)
        except Exception as e:
            log.error(f"Webhook alert fail: {e}")

    # 通过 API 推送到已知群聊
    t = api_token()
    if t and _chat_ids_cache:
        for cid in _chat_ids_cache[:3]:
            try:
                requests.post(
                    f"{API}/im/v1/messages?receive_id_type=chat_id&receive_id={cid}",
                    headers={"Authorization": f"Bearer {t}", "Content-Type": "application/json"},
                    json={"msg_type": "interactive", "content": card, "receive_id": cid},
                    timeout=10)
            except Exception as e:
                log.error(f"API alert fail for {cid[:10]}: {e}")


def _build_radar_card(signal: dict) -> str:
    """构造盘中雷达候选股提醒卡片。"""
    code = signal.get("code", "?")
    name = signal.get("name", code)
    sector = signal.get("sector", "-")
    sig = signal.get("t0_signal", "BUY")
    score = signal.get("t0_score", 0)
    pct = signal.get("pct_change", 0)
    amount = signal.get("amount", 0) or 0
    flow = signal.get("fund_flow", 0) or 0
    color = "green" if "BUY" in sig else "yellow"

    card = {
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {"tag": "plain_text", "content": f"🔥 盘中雷达: {code} {name}"},
            "template": color,
        },
        "elements": [
            {"tag": "div", "text": {"tag": "lark_md",
                "content": f"**{sector}** 热点候选，T+0 信号 **{sig}** ({score:+.2f})"}},
            {"tag": "hr"},
            {"tag": "div", "fields": [
                {"is_short": True, "text": {"tag": "lark_md",
                    "content": f"**现价**\n{signal.get('close', '-')}"}},
                {"is_short": True, "text": {"tag": "lark_md",
                    "content": f"**涨跌幅**\n{pct:+.2f}%"}},
            ]},
            {"tag": "div", "fields": [
                {"is_short": True, "text": {"tag": "lark_md",
                    "content": f"**成交额**\n{amount/1e8:.2f} 亿"}},
                {"is_short": True, "text": {"tag": "lark_md",
                    "content": f"**板块资金**\n{flow/1e8:.2f} 亿"}},
            ]},
            {"tag": "hr"},
            {"tag": "div", "text": {"tag": "lark_md",
                "content": f"**触发原因**\n{signal.get('reason', '')}"}},
            {"tag": "note", "elements": [{"tag": "plain_text",
                "content": f"{signal.get('t0_time', '-') } | 关注信号，不是自动下单"}]},
        ],
    }
    return json.dumps(card, ensure_ascii=False)


def _run_market_radar():
    """运行板块雷达并推送新信号。"""
    global _radar_last_run
    if not RADAR_ENABLED:
        return
    now_ts = time.time()
    if _radar_last_run is not None and now_ts - _radar_last_run < RADAR_INTERVAL:
        return
    _radar_last_run = now_ts

    try:
        from src.market_radar import MarketRadar
        radar = MarketRadar()
        result = radar.scan()
        signals = result.get("signals", [])
        top_names = [s.get("sector", "") for s in result.get("top_sectors", [])[:3]]
        log.info("[RADAR] sectors=%s candidates=%s signals=%s elapsed=%ss",
                 top_names, len(result.get("candidates", [])), len(signals),
                 result.get("elapsed_seconds"))
        for sig in signals:
            code = sig.get("code")
            last = _radar_alerted.get(code, 0)
            if now_ts - last < RADAR_COOLDOWN:
                continue
            _radar_alerted[code] = now_ts
            _send_alert_to_chats(code, _build_radar_card(sig))
    except Exception as e:
        log.error(f"[RADAR] scan failed: {e}")


def _monitor_loop():
    """后台监控线程主循环。"""
    global monitor_running
    log.info(f"[MONITOR] Thread started, interval={MONITOR_INTERVAL}s")
    was_trading = None  # 上一次是否在交易时段

    while monitor_running:
        try:
            trading_now = _is_trading_time()

            if trading_now:
                was_trading = True
                _run_market_radar()

                with watchlist_lock:
                    codes = list(watchlist)

                if codes:
                    log.info(f"[MONITOR] Scanning {len(codes)} stocks: {codes}")
                    for code in codes:
                        _scan_one_stock(code)
                        time.sleep(2)
            else:
                if was_trading or was_trading is None:
                    log.info(f"[MONITOR] 非交易时段，休眠中...")
                was_trading = False

            # 分段休眠，以便能及时响应 monitor_running = False
            for _ in range(MONITOR_INTERVAL // 10):
                if not monitor_running:
                    break
                time.sleep(10)
        except Exception as e:
            log.error(f"[MONITOR] Loop error: {e}")
            time.sleep(60)

    log.info("[MONITOR] Thread stopped")


# ================================================================
# 监控命令处理
# ================================================================
def handle_monitor_add(codes: list, msg_id: str):
    """添加个股到监控池。"""
    global watchlist
    with watchlist_lock:
        added = [c for c in codes if c not in watchlist]
        for c in added:
            watchlist.append(c)
        _save_watchlist()
        current = list(watchlist)

    if added:
        text = f"✅ 已添加监控: {', '.join(added)}\n当前监控池 ({len(current)} 只): {', '.join(current) if current else '无'}"
    else:
        text = f"股票已在监控池中\n当前监控池 ({len(current)} 只): {', '.join(current)}"
    api_reply(msg_id, json.dumps({"text": text}))


def handle_monitor_remove(codes: list, msg_id: str):
    """从监控池移除个股。"""
    global watchlist
    with watchlist_lock:
        removed = [c for c in codes if c in watchlist]
        for c in removed:
            watchlist.remove(c)
        _save_watchlist()
        current = list(watchlist)

    if removed:
        text = f"❌ 已取消监控: {', '.join(removed)}\n当前监控池 ({len(current)} 只): {', '.join(current) if current else '无'}"
    else:
        text = f"股票不在监控池中\n当前监控池 ({len(current)} 只): {', '.join(current) if current else '无'}"
    api_reply(msg_id, json.dumps({"text": text}))


def handle_monitor_list(msg_id: str):
    """查看当前监控池。"""
    with watchlist_lock:
        current = list(watchlist)
    if current:
        lines = [f"当前监控池 ({len(current)} 只):", ""]
        for i, c in enumerate(current, 1):
            lines.append(f"  {i}. {c}")
        lines.append("")
        lines.append("发送「监控 代码」添加 | 「取消监控 代码」移除")
    else:
        lines = ["监控池为空", "发送「监控 600105」开始监控"]
    api_reply(msg_id, json.dumps({"text": "\n".join(lines)}))


def handle_radar_now(msg_id: str):
    """手动运行一次盘中雷达并回复摘要。"""
    try:
        from src.market_radar import MarketRadar
        api_reply(msg_id, json.dumps({"text": "正在运行盘中雷达..."}))
        result = MarketRadar().scan()
        sectors = result.get("top_sectors", [])[:5]
        signals = result.get("signals", [])[:5]
        lines = [f"盘中雷达完成，用时 {result.get('elapsed_seconds')} 秒", "", "热点板块:"]
        for i, s in enumerate(sectors, 1):
            lines.append(
                f"{i}. {s.get('sector')} ({s.get('sector_type')}) "
                f"热度={s.get('hot_score', 0):.0f} 涨幅={s.get('sector_pct', 0):+.2f}%"
            )
        lines.append("")
        lines.append("候选信号:")
        if signals:
            for s in signals:
                lines.append(f"{s['code']} {s['name']} {s['t0_signal']} - {s['reason']}")
                _send_alert_to_chats(s["code"], _build_radar_card(s))
        else:
            lines.append("暂无 T+0 共振买入信号")
        api_reply(msg_id, json.dumps({"text": "\n".join(lines)}))
    except Exception as e:
        api_reply(msg_id, json.dumps({"text": f"雷达运行失败: {e}"}))


# ================================================================
# 轮询
# ================================================================
# 缓存 chat_ids，避免每次都调 chats API
_chat_ids_cache = []

def poll_once():
    global _chat_ids_cache

    # 首次或缓存为空时，获取会话列表；失败则用已知 chat_id
    if not _chat_ids_cache:
        chats = api_get("/im/v1/chats", {"page_size": 50, "sort_type": "ByCreateTimeDesc"})
        if chats and chats.get("code") == 0:
            _chat_ids_cache = [c["chat_id"] for c in chats.get("data", {}).get("items", [])]
        if not _chat_ids_cache and KNOWN_CHAT_ID:
            _chat_ids_cache = [KNOWN_CHAT_ID]
        if not _chat_ids_cache:
            log.warning("No chat found; set FEISHU_CHAT_ID or add bot to a group")
            return
        log.info(f"Using {len(_chat_ids_cache)} chat(s)")

    for cid in _chat_ids_cache:
        try:
            msgs = api_get("/im/v1/messages", {
                "container_id_type": "chat", "container_id": cid,
                "page_size": 10, "sort_type": "ByCreateTimeDesc",
            })
            if not msgs:
                log.warning(f"Messages API returned None for {cid[:10]}")
                continue
            if msgs.get("code") != 0:
                log.warning(f"Messages API error: code={msgs.get('code')} msg={msgs.get('msg')}")
                continue

            items = msgs.get("data", {}).get("items", [])
            log.info(f"Got {len(items)} messages from {cid[:10]}")

            for msg in items:
                mid = msg.get("message_id", "")
                if mid in seen_messages:
                    continue
                seen_messages.add(mid)
                _seen_order.append(mid)

                if msg.get("msg_type") != "text":
                    continue

                # 跳过机器人自己发的消息：只要 sender.id_type 是 app_id 就是机器人发的
                sender = msg.get("sender", {})
                if sender.get("id_type") == "app_id":
                    continue

                # 飞书 API 返回格式: body.content 是 JSON 字符串，内含 text 字段
                raw = msg.get("body", {}).get("content", msg.get("content", "{}"))
                if isinstance(raw, str):
                    try: text = json.loads(raw).get("text", "")
                    except: text = raw
                else:
                    text = str(raw) if raw else ""
                text = str(text).strip()
                if not text:
                    continue

                # 二次防护：内容匹配机器人回复（含 emoji 前缀变体）
                _bot_reply_patterns = [
                    "预测中（", "当前监控池", "监控池为空",
                    "已添加监控", "已取消监控", "✅ 已添加监控", "❌ 已取消监控",
                    "股票已在监控池中", "股票不在监控池中",
                    "请提供要取消监控的股票代码",
                ]
                if any(p in text for p in _bot_reply_patterns):
                    continue

                # ---- 监控命令检测 ----
                text_lower = text.lower()
                is_monitor_cmd = False

                # 调试：记录收到的消息文本
                log.info(f"Msg text: [{text}] sender={sender.get('id_type','?')}:{sender.get('id','?')[:15]}")

                # 盘中雷达
                if text_lower.strip() in ["雷达", "盘中雷达", "radar", "market radar"]:
                    handle_radar_now(mid)
                    is_monitor_cmd = True

                # 监控列表
                elif any(kw in text_lower for kw in ["监控列表", "monlist", "watchlist", "监控池"]):
                    handle_monitor_list(mid)
                    is_monitor_cmd = True

                # 取消监控 / 移除监控
                elif any(kw in text_lower for kw in ["取消监控", "unmonitor", "移除监控", "删除监控"]):
                    codes = list(set(re.findall(r'\b(\d{6})\b', text)))
                    if codes:
                        handle_monitor_remove(codes, mid)
                    else:
                        api_reply(mid, json.dumps({"text": "请提供要取消监控的股票代码，如：取消监控 600105"}))
                    is_monitor_cmd = True

                # 添加监控
                elif any(kw in text_lower for kw in ["监控", "monitor", "加入监控"]):
                    codes = list(set(re.findall(r'\b(\d{6})\b', text)))
                    if codes:
                        handle_monitor_add(codes, mid)
                    # "监控" 单独出现且无代码时，当作查看监控列表
                    elif text_lower.strip() in ["监控", "monitor"]:
                        handle_monitor_list(mid)
                    else:
                        # 可能只有"监控"但没有代码，显示列表
                        handle_monitor_list(mid)
                    is_monitor_cmd = True

                if is_monitor_cmd:
                    continue

                # T+0 日内模式 vs 日线模式
                t0_mode = "t0" in text_lower or "t+0" in text_lower or "日内" in text_lower or "盘中" in text_lower

                # 提取股票代码
                codes = list(set(re.findall(r'\b(\d{6})\b', text)))
                if not codes:
                    continue

                log.info(f"New msg in {cid[:10]}: t0={t0_mode} codes={codes}")
                api_reply(mid, json.dumps({"text": f"预测中（{'T+0日内' if t0_mode else '5日中线'}模式）..."}), "text")

                for code in codes:
                    if t0_mode:
                        result = do_t0_predict(code)
                        card = build_t0_card(result)
                    else:
                        result = do_predict(code)
                        card = build_card(result)
                    api_reply(mid, card, "interactive")
                    time.sleep(0.5)

        except Exception as e:
            log.error(f"Chat error {cid[:10]}: {e}")

    # FIFO 淘汰：超出上限时丢弃最早的一半，避免无限增长
    if len(seen_messages) > _SEEN_MAX:
        half = _SEEN_MAX // 2
        for old_mid in _seen_order[:half]:
            seen_messages.discard(old_mid)
        del _seen_order[:half]


# ================================================================
# 主入口
# ================================================================
if __name__ == "__main__":
    print("=" * 50)
    print("  Feishu Stock Bot (Polling)")
    print("=" * 50)
    print(f"  App: {APP_ID[:25]}...")
    print(f"  Poll: every 10s | No ngrok needed")
    print("=" * 50)

    if not APP_ID or not APP_SECRET:
        print("[FATAL] .env missing")
        exit(1)

    t = api_token()
    if not t:
        print("[FATAL] Auth failed")
        exit(1)
    print("[OK] API auth ok")

    print("[INFO] Loading model...")
    get_predictor()

    # Check chats
    chats = api_get("/im/v1/chats", {"page_size": 50})
    if chats and chats.get("code") == 0:
        items = chats.get("data", {}).get("items", [])
        _chat_ids_cache = [c["chat_id"] for c in items]
        print(f"[OK] Found {len(items)} chat(s)")
        for c in items:
            print(f"     - {c.get('name', c.get('chat_id','?'))}")
    else:
        print("[WARN] No chats - add bot to a group first!")

    print()
    print("[RUN] Polling messages every 10s... (Ctrl+C to stop)")
    print()

    # 加载监控池
    _load_watchlist()
    if watchlist:
        print(f"[OK] Watchlist loaded: {watchlist}")
    else:
        print("[INFO] Watchlist empty, send e.g. 「监控 600105」to start monitoring")

    # 启动后台监控线程
    mon_thread = threading.Thread(target=_monitor_loop, daemon=True, name="t0-monitor")
    mon_thread.start()
    print("[OK] Monitor thread started")

    # 启动每日自动回测线程
    bt_thread = threading.Thread(target=_daily_auto_backtest, daemon=True, name="auto-backtest")
    bt_thread.start()
    print("[OK] Auto backtest thread started (daily at 15:05)")

    try:
        while True:
            try:
                poll_once()
            except Exception as e:
                log.error(f"Poll error (will retry): {e}")
                time.sleep(30)
            time.sleep(10)
    except KeyboardInterrupt:
        print("\n[DONE] Stopping...")
        monitor_running = False
        mon_thread.join(timeout=15)
        print("[DONE] Stopped")
