# -*- coding: utf-8 -*-
"""
消息推送模块 - 飞书自定义机器人
================================
通过 Webhook 发送交易信号卡片到飞书群/手机端。
支持交互卡片 (Interactive Card) 格式，Markdown 渲染。
"""

import json
import time
import requests


# ================================================================
# 飞书消息卡片构造器
# ================================================================
class FeishuNotifier:
    """
    飞书 Webhook 消息推送类。
    使用交互卡片 (Interactive Card) 格式，手机端渲染效果专业。
    """

    # 卡片配色方案
    COLOR_MAP = {
        "buy":        "green",    # 买入
        "sell":       "red",      # 卖出
        "rebalance":  "yellow",   # 调仓
    }

    ACTION_EMOJI = {
        "buy":        "🟢 买入",
        "sell":       "🔴 卖出",
        "rebalance":  "🟡 调仓",
    }

    def __init__(self, webhook_url: str):
        """
        webhook_url: 飞书自定义机器人 Webhook 地址
        """
        self.webhook_url = webhook_url

    # ================================================================
    # 核心方法：发送交易信号卡片
    # ================================================================
    def send_trading_signal(
        self,
        date: str,
        action: str,
        stock_code: str,
        stock_name: str,
        position: str,
        score: float,
        extra_info: dict = None,
    ) -> bool:
        """
        发送交易信号到飞书。

        参数:
            date       : 交易日期, 如 "2026-05-15"
            action     : "buy" / "sell" / "rebalance"
            stock_code : 股票代码, 如 "603308"
            stock_name : 股票名称, 如 "应流股份"
            position   : 建议仓位, 如 "20%"
            score      : 模型评分 (0~1 之间)
            extra_info : 额外字段, 如 {"止损价": "15.20", "理由": "MACD金叉"}
        返回:
            bool: 发送成功返回 True
        """
        color = self.COLOR_MAP.get(action, "blue")
        emoji = self.ACTION_EMOJI.get(action, action)

        card = {
            "msg_type": "interactive",
            "card": {
                "header": {
                    "title": {
                        "tag": "plain_text",
                        "content": f"🤖 量化交易信号 | {date}",
                    },
                    "template": color,
                },
                "elements": [
                    # ---- 交易动作 ----
                    {
                        "tag": "div",
                        "fields": [
                            {
                                "is_short": True,
                                "text": {
                                    "tag": "lark_md",
                                    "content": f"**🎯 交易动作**\n{emoji}",
                                },
                            },
                            {
                                "is_short": True,
                                "text": {
                                    "tag": "lark_md",
                                    "content": f"**🤖 模型评分**\n{score:.4f}",
                                },
                            },
                        ],
                    },
                    {"tag": "hr"},
                    # ---- 标的信息 ----
                    {
                        "tag": "div",
                        "fields": [
                            {
                                "is_short": True,
                                "text": {
                                    "tag": "lark_md",
                                    "content": f"**📊 标的名称**\n{stock_name}",
                                },
                            },
                            {
                                "is_short": True,
                                "text": {
                                    "tag": "lark_md",
                                    "content": f"**# 股票代码**\n{stock_code}",
                                },
                            },
                        ],
                    },
                    {"tag": "hr"},
                    # ---- 仓位与评分 ----
                    {
                        "tag": "div",
                        "fields": [
                            {
                                "is_short": True,
                                "text": {
                                    "tag": "lark_md",
                                    "content": f"**💰 建议仓位**\n{position}",
                                },
                            },
                            {
                                "is_short": True,
                                "text": {
                                    "tag": "lark_md",
                                    "content": f"**📅 交易日期**\n{date}",
                                },
                            },
                        ],
                    },
                ],
            },
        }

        # ---- 附加信息 ----
        if extra_info:
            extra_lines = "\n".join(
                f"**{k}**：{v}" for k, v in extra_info.items()
            )
            card["card"]["elements"].append({"tag": "hr"})
            card["card"]["elements"].append({
                "tag": "div",
                "text": {
                    "tag": "lark_md",
                    "content": f"**📝 补充信息**\n{extra_lines}",
                },
            })

        # ---- 底部时间戳 ----
        card["card"]["elements"].append({"tag": "hr"})
        card["card"]["elements"].append({
            "tag": "note",
            "elements": [
                {
                    "tag": "plain_text",
                    "content": f"⏱ 生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
                }
            ],
        })

        return self._send(card)

    # ================================================================
    # 批量调仓通知（一天多只股票）
    # ================================================================
    def send_batch_signal(
        self,
        date: str,
        trades: list,
    ) -> bool:
        """
        发送批量调仓信号。

        trades: list of dict, 每项包含:
            {action, stock_code, stock_name, position, score}
        """
        n_buy = sum(1 for t in trades if t.get("action") == "buy")
        n_sell = sum(1 for t in trades if t.get("action") == "sell")
        n_hold = len(trades) - n_buy - n_sell

        # 构建持仓表格
        table_lines = []
        for i, t in enumerate(trades):
            emoji = {"buy": "🟢", "sell": "🔴", "rebalance": "🟡"}.get(t["action"], "⚪")
            table_lines.append(
                f"{emoji} **{t['stock_name']}** ({t['stock_code']})  "
                f"仓位: {t['position']}  |  评分: {t['score']:.4f}"
            )

        card = {
            "msg_type": "interactive",
            "card": {
                "header": {
                    "title": {
                        "tag": "plain_text",
                        "content": f"📊 批量调仓信号 | {date}",
                    },
                    "template": "blue",
                },
                "elements": [
                    {
                        "tag": "div",
                        "text": {
                            "tag": "lark_md",
                            "content": (
                                f"**调仓汇总**：买入 {n_buy} 只 / 卖出 {n_sell} 只 / 持有 {n_hold} 只\n\n"
                                + "\n".join(table_lines)
                            ),
                        },
                    },
                    {"tag": "hr"},
                    {
                        "tag": "note",
                        "elements": [
                            {
                                "tag": "plain_text",
                                "content": f"⏱ 信号时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
                            }
                        ],
                    },
                ],
            },
        }

        return self._send(card)

    # ================================================================
    # 简单文本消息（用于告警/异常通知）
    # ================================================================
    def send_text(self, title: str, content: str) -> bool:
        """发送简单富文本消息。"""
        payload = {
            "msg_type": "post",
            "content": {
                "post": {
                    "zh_cn": {
                        "title": title,
                        "content": [[{"tag": "text", "text": content}]],
                    }
                }
            },
        }
        return self._send(payload)

    # ================================================================
    # 底层发送
    # ================================================================
    def _send(self, payload: dict) -> bool:
        """发送 POST 请求到飞书 Webhook。"""
        try:
            resp = requests.post(
                self.webhook_url,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=10,
            )
            result = resp.json()
            if result.get("code") == 0:
                print(f"[飞书] 消息发送成功: StatusMessageId={result.get('data', {}).get('StatusMessageId', 'N/A')}")
                return True
            else:
                print(f"[飞书] 发送失败: code={result.get('code')}, msg={result.get('msg')}")
                return False
        except Exception as e:
            print(f"[飞书] 发送异常: {e}")
            return False


# ================================================================
# 本地测试
# ================================================================
if __name__ == "__main__":
    import os

    WEBHOOK_URL = os.environ.get("FEISHU_WEBHOOK", "")
    if not WEBHOOK_URL:
        raise SystemExit("FEISHU_WEBHOOK 未配置，跳过本地发送测试。")

    notifier = FeishuNotifier(WEBHOOK_URL)

    print("=" * 60)
    print("  飞书通知模块 - 本地测试")
    print("=" * 60)

    # 测试 1: 单条买入信号
    print("\n[测试 1] 发送买入信号卡片...")
    notifier.send_trading_signal(
        date="2026-05-15",
        action="buy",
        stock_code="603308",
        stock_name="应流股份",
        position="20%",
        score=0.8521,
        extra_info={
            "预测理由": "MACD金叉 + RSI超卖反弹",
            "止损价": "15.20",
            "目标价": "19.50",
        },
    )

    time.sleep(1)

    # 测试 2: 批量调仓信号
    print("\n[测试 2] 发送批量调仓信号...")
    notifier.send_batch_signal(
        date="2026-05-15",
        trades=[
            {"action": "buy",  "stock_code": "603308", "stock_name": "应流股份", "position": "20%", "score": 0.8521},
            {"action": "buy",  "stock_code": "000001", "stock_name": "平安银行", "position": "15%", "score": 0.7812},
            {"action": "buy",  "stock_code": "600519", "stock_name": "贵州茅台", "position": "15%", "score": 0.7654},
            {"action": "sell", "stock_code": "000858", "stock_name": "五粮液",   "position": "0%",  "score": 0.3210},
            {"action": "sell", "stock_code": "601318", "stock_name": "中国平安", "position": "0%",  "score": 0.2891},
            {"action": "rebalance", "stock_code": "600036", "stock_name": "招商银行", "position": "10%", "score": 0.6500},
            {"action": "rebalance", "stock_code": "002415", "stock_name": "海康威视", "position": "10%", "score": 0.6230},
        ],
    )

    time.sleep(1)

    # 测试 3: 简单文本告警
    print("\n[测试 3] 发送告警消息...")
    notifier.send_text(
        title="⚠️ 系统告警",
        content="模型预测得分异常：今日平均得分低于 0.3，建议暂停交易。",
    )

    print("\n[OK] 测试完成，请检查飞书消息。")
