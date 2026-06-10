# -*- coding: utf-8 -*-
"""
量化交易控制台
==============
统一入口：个股预测 / T+0 信号 / 回测验证 / 模型概览

启动: streamlit run dashboard.py
"""

import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("NO_PROXY", "*")
os.environ.setdefault("no_proxy", "*")

import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="量化交易控制台", page_icon="📊", layout="wide")

# ---- 页面初始化 ----
if "history" not in st.session_state:
    st.session_state.history = []
if "monitor_stocks" not in st.session_state:
    st.session_state.monitor_stocks = ["600105", "603308"]
if "recent_codes" not in st.session_state:
    st.session_state.recent_codes = []  # [(code, name), ...]


def _record_code(code: str, name: str = ""):
    """记入最近使用列表，保持去重 + 最多 10 条。"""
    rec = st.session_state.recent_codes
    rec = [(c, n) for c, n in rec if c != code]
    rec.insert(0, (code, name or code))
    st.session_state.recent_codes = rec[:10]


def _get_code_name(code: str) -> str:
    """快速获取股票名称（缓存）。"""
    try:
        import akshare as ak
        tx = f"sz{code}" if code.startswith(("0","2","3")) else f"sh{code}"
        df = ak.stock_zh_a_hist_tx(symbol=tx, start_date="20260101",
                                    end_date=pd.Timestamp.now().strftime("%Y%m%d"),
                                    adjust="qfq")
        return code  # 腾讯接口不返回名称，先用代码
    except Exception:
        return code


# ================================================================
# 标题
# ================================================================
st.markdown("""
<div style="text-align:center; padding:10px 0 0 0;">
    <h1 style="margin:0;">📊 量化交易控制台</h1>
    <p style="color:#888;">多因子 ML · T+0 日内 · 个股回测</p>
</div>
""", unsafe_allow_html=True)
st.divider()


# ================================================================
# 标签页
# ================================================================
tab_names = ["🔮 股票预测", "⚡ T+0 日内", "📈 个股回测", "🎛 自动调参", "📋 历史记录"]
t1, t2, t3, t4, t5 = st.tabs(tab_names)


# ================================================================
# Tab 1: 股票预测
# ================================================================
with t1:
    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("选择或输入股票")
        # 最近使用过的代码
        recent_opts = [f"{c} {n}" for c, n in st.session_state.recent_codes] if st.session_state.recent_codes else []
        recent_opts.append("🆕 手动输入...")
        selected = st.selectbox("最近查询", recent_opts, label_visibility="collapsed")

        if selected == "🆕 手动输入..." or not recent_opts:
            code_input = st.text_input("六位代码", placeholder="600519", label_visibility="collapsed")
            code_input = code_input.strip().zfill(6) if code_input else ""
        else:
            code_input = selected.split()[0].strip().zfill(6)

        quick_codes = st.multiselect("再加几只",
            ["000001","600519","000858","601318","600036","603308","600105","300750"],
            [], placeholder="可多选")

        all_codes = []
        if code_input and len(code_input) == 6: all_codes.append(code_input)
        all_codes.extend(quick_codes)
        all_codes = list(set(all_codes))

        do_predict = st.button("开始预测", type="primary", use_container_width=True,
                               disabled=len(all_codes) == 0)

    with col2:
        if do_predict and all_codes:
            with st.spinner(f"正在预测 {', '.join(all_codes)} ..."):
                from src.stock_predictor import StockPredictor
                p = StockPredictor()
                results = []
                for c in all_codes:
                    try:
                        r = p.predict(c)
                        results.append(r)
                    except Exception as e:
                        results.append({"code": c, "error": str(e)})
                st.session_state.history.extend(results)

            for r in results:
                if "error" in r:
                    st.error(f"**{r['code']}** {r['error']}")
                    continue

                sig = r.get("signal", "HOLD")
                color = "#2e7d32" if "BUY" in sig else ("#c62828" if "SELL" in sig else "#f57f17")

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("预期 5 日收益", f"{r.get('score',0):+.2%}")
                c2.metric("上涨概率", f"{r.get('prob_up',0.5):.1%}")
                c3.metric("截面排名", f"#{r.get('rank','?')}/{r.get('total_stocks','?')}")
                c4.metric("综合信号", f"**{sig}**")

                st.progress(max(0, min(1, 1 - r.get("percentile", 0.5))),
                           f"排名前 {r.get('percentile',0):.1%} · 价格 {r.get('close','-')} · 日期 {r.get('date','-')}")
                st.divider()


# ================================================================
# Tab 2: T+0 日内
# ================================================================
with t2:
    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("T+0 日内预测")
        t0_input = st.text_input("股票代码", placeholder="600105", key="t0_code", label_visibility="collapsed")
        t0_input = t0_input.strip().zfill(6) if t0_input else ""

        t0_quick = st.multiselect("快捷", ["600105","603308","000001","600519","300750"],
                                  [], placeholder="多选", key="t0_quick")

        t0_codes = []
        if t0_input and len(t0_input) == 6: t0_codes.append(t0_input)
        t0_codes.extend(t0_quick)
        t0_codes = list(set(t0_codes))

        do_t0 = st.button("T+0 预测", type="primary", use_container_width=True,
                          disabled=len(t0_codes) == 0)

        st.divider()
        st.caption("T+0 使用 60 天 5 分钟 K 线，规则 + 神经网络融合评分。约 6 秒一只。")

    with col2:
        if do_t0 and t0_codes:
            with st.spinner(f"T+0 预测 {len(t0_codes)} 只..."):
                from src.t0_predictor import T0Predictor
                t0_results = []
                for c in t0_codes:
                    try:
                        t0 = T0Predictor(lookback_days=60)
                        r = t0.predict(c)
                        t0_results.append(r)
                    except Exception as e:
                        t0_results.append({"symbol": c, "error": str(e)})
                st.session_state.history.extend(t0_results)

            for r in t0_results:
                if "error" in r:
                    st.error(f"**{r.get('symbol','?')}** {r.get('error')}")
                    continue

                sig = r.get("signal", "HOLD")
                color = "#2e7d32" if "BUY" in sig else ("#c62828" if "SELL" in sig else "#f57f17")

                c1, c2, c3 = st.columns(3)
                c1.metric("最新价", f"{r.get('close','-'):.2f}")
                c2.metric("RSI(14)", f"{r.get('rsi','-'):.1f}")
                c3.metric("信号", sig)

                c4, c5, c6 = st.columns(3)
                c4.metric("综合得分", f"{r.get('score_normalized',0):+.2f}")
                c5.metric("VWAP偏离", r.get("vwap_bias","-"))
                nn_p = r.get("neural_prob")
                c6.metric("NN 概率", f"{nn_p:.1%}" if nn_p is not None else "N/A")

                flow = r.get("order_flow", {})
                if flow.get("available"):
                    f1, f2, f3 = st.columns(3)
                    f1.metric("近似单数差", f"{flow.get('tick_count_diff', 0):+d}",
                              delta=f"{flow.get('tick_count_diff_ratio', 0):+.1%}")
                    f2.metric("主动金额差", f"{flow.get('active_amount_diff_ratio', 0):+.1%}")
                    f3.metric("大单金额差", f"{flow.get('large_amount_diff_ratio', 0):+.1%}")

                # 评分明细
                with st.expander("评分明细"):
                    detail = r.get("scores_detail", {})
                    if detail:
                        for k, v in detail.items():
                            bar = "█" * abs(int(v * 5))
                            st.text(f"  {v:+.1f}  {k:30s} {bar}")

                # 最近信号
                sigs = r.get("signals", [])
                if sigs:
                    df_sig = pd.DataFrame(sigs)
                    st.line_chart(df_sig.set_index("time")["score"])

                st.divider()


# ================================================================
# Tab 3: 个股回测
# ================================================================
with t3:
    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("个股滚动回测")
        st.caption("用股票自身历史数据验证模型是否有效")

        bt_code = st.text_input("代码", placeholder="600105", key="bt_code", label_visibility="collapsed")
        bt_code = bt_code.strip().zfill(6) if bt_code else ""

        col_a, col_b = st.columns(2)
        start_d = col_a.date_input("起始日期", pd.Timestamp.now() - pd.Timedelta(days=730),
                                   key="bt_start")
        end_d = col_b.date_input("结束日期", pd.Timestamp.now(), key="bt_end")
        strategy_label = st.selectbox(
            "策略模式",
            ["风险控制：默认持有，弱信号降仓", "旧版择时：预测不涨就空仓"],
            index=0,
        )
        strategy_mode = "risk_control" if strategy_label.startswith("风险控制") else "long_cash"

        do_bt = st.button("开始回测", type="primary", use_container_width=True,
                          disabled=not bt_code)
        intraday_days = st.slider("分时回测天数", min_value=20, max_value=120, value=60, step=20)
        intraday_profile_label = st.selectbox(
            "分时风控模式",
            ["保守：少降仓，避免错过主升段", "均衡：旧版，更积极降仓"],
            index=0,
        )
        intraday_profile = "conservative" if intraday_profile_label.startswith("保守") else "balanced"
        do_intraday_bt = st.button("分时风险控制回测", use_container_width=True,
                                   disabled=not bt_code)

    with col2:
        if do_bt and bt_code:
            with st.spinner(f"回测 {bt_code}（Walk-Forward, 约 30 秒）..."):
                from src.stock_backtest import StockWalkForward
                bt = StockWalkForward(bt_code, train_window=500, test_window=20,
                                     start_date=start_d.strftime("%Y%m%d"),
                                     end_date=end_d.strftime("%Y%m%d"),
                                     strategy_mode=strategy_mode)
                try:
                    bt.run()
                    m = bt.metrics

                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("方向准确率", f"{m['direction_accuracy']:.1%}",
                              delta="有效" if m['direction_accuracy'] > 0.55 else "弱")
                    c2.metric("Rank IC", f"{m['rank_ic']:.4f}",
                              delta="正向" if m['rank_ic'] > 0 else "负向")
                    test_buy_hold = m.get("buy_hold_return", 0)
                    excess = m["total_return"] - test_buy_hold
                    c3.metric("策略测试期收益", f"{m['total_return']:+.2%}",
                              delta=f"测试期买入持有 {test_buy_hold:+.2%}")
                    c4.metric("最大回撤", f"{m['max_drawdown']:.2%}")
                    st.caption(f"同一测试期对比：策略相对买入持有 {excess:+.2%}；"
                               f"全下载区间买入持有 {m.get('full_buy_hold', 0):+.2%} 仅作背景参考。")
                    st.caption(f"策略模式：{m.get('strategy_mode', strategy_mode)}")

                    # 自动设定该股票的 NN 权重
                    from src.auto_tuner import get_tuner
                    tuner = get_tuner()
                    tuner.auto_set_from_backtest(bt_code, m['direction_accuracy'], m['rank_ic'])
                    nn_w = tuner.get_stock_nn_weight(bt_code)

                    if m['rank_ic'] > 0.05 and m['direction_accuracy'] > 0.55:
                        st.success(f"结论: 模型对该股**有效**，NN 权重自动设为 {nn_w:.0%}")
                    elif m['rank_ic'] > 0:
                        st.info(f"结论: 模型有**弱预测力**，NN 权重自动设为 {nn_w:.0%}")
                    else:
                        st.warning(f"结论: 模型对该股**不适用**，NN 权重自动设为 {nn_w:.0%}")

                    # 策略 vs 基准（均用实际 1 日收益率）
                    st.subheader("策略 vs 买入持有 对比")
                    df = bt.results.tail(120).copy()
                    if hasattr(bt, 'daily_benchmark') and bt.daily_benchmark:
                        bench_eq = [1.0]
                        for r in bt.daily_benchmark:
                            bench_eq.append(bench_eq[-1] * (1 + r))
                        bench_eq = bench_eq[1:]
                    else:
                        bench_eq = [1.0] * len(bt.equity)

                    # 对齐策略净值
                    eq_arr = np.array(bt.equity)
                    if len(eq_arr) > len(bench_eq):
                        eq_arr = eq_arr[-len(bench_eq):]
                    elif len(bench_eq) > len(eq_arr):
                        bench_eq = bench_eq[-len(eq_arr):]

                    chart_df = pd.DataFrame({
                        "策略净值": eq_arr,
                        "买入持有": bench_eq,
                    }, index=range(len(eq_arr)))
                    st.line_chart(chart_df, height=300)

                    # 持仓状态
                    pos_arr = np.array(bt.positions)[-120:] if len(bt.positions) >= 120 else np.array(bt.positions)
                    st.subheader("持仓状态 (1=多, 0=空, -0.5=空)")
                    st.area_chart(pd.DataFrame({"仓位": pos_arr}, index=range(len(pos_arr))),
                                  height=120)

                except Exception as e:
                    st.error(f"回测失败: {e}")

        if do_intraday_bt and bt_code:
            with st.spinner(f"分时回测 {bt_code}（最近 {intraday_days} 天，轻量规则模式）..."):
                try:
                    from src.intraday_backtest import IntradayRiskBacktest
                    ibt = IntradayRiskBacktest(
                        bt_code,
                        lookback_days=intraday_days,
                        profile=intraday_profile,
                    )
                    ibt.run()
                    m = ibt.metrics

                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("分时策略收益", f"{m['total_return']:+.2%}",
                              delta=f"买入持有 {m['buy_hold_return']:+.2%}")
                    c2.metric("超额收益", f"{m['excess_return']:+.2%}")
                    c3.metric("最大回撤", f"{m['max_drawdown']:.2%}",
                              delta=f"持有 {m['buy_hold_max_drawdown']:.2%}")
                    c4.metric("交易次数", f"{m['num_trades']}")
                    st.caption(f"平均仓位 {m['avg_weight']:.1%} · 降仓占比 {m['risk_off_ratio']:.1%} · "
                               f"模式 {m.get('profile', intraday_profile)} · "
                               "轻量模式不逐根跑 NN，不逐根拉逐笔成交")
                    with st.expander("分时诊断"):
                        d1, d2, d3 = st.columns(3)
                        d1.metric("降仓净贡献", f"{m.get('net_risk_control_contribution', 0):+.2%}")
                        d2.metric("避开下跌", f"{m.get('avoided_downside', 0):+.2%}")
                        d3.metric("错过上涨", f"{m.get('missed_upside', 0):+.2%}")
                        d4, d5, d6, d7 = st.columns(4)
                        d4.metric("弱信号后1根", f"{m.get('weak_signal_next_return', 0):+.3%}",
                                  delta=f"3根 {m.get('weak_signal_next3_return', 0):+.3%}")
                        d5.metric("强信号后1根", f"{m.get('strong_signal_next_return', 0):+.3%}",
                                  delta=f"3根 {m.get('strong_signal_next3_return', 0):+.3%}")
                        d6.metric("降仓K线均值", f"{m.get('reduced_bar_return_mean', 0):+.3%}")
                        d7.metric("满仓K线均值", f"{m.get('full_bar_return_mean', 0):+.3%}")
                        st.caption(
                            "判断方式：如果“错过上涨”明显大于“避开下跌”，说明分时规则错杀；"
                            "如果弱信号后收益仍为正，说明弱信号预测不准；"
                            "如果信号有效但收益仍差，通常是恢复仓位太慢或成本/执行参数问题。"
                        )

                    chart_df = pd.DataFrame({
                        "分时策略": np.array(ibt.equity),
                        "买入持有": np.array(ibt.benchmark),
                    })
                    st.line_chart(chart_df, height=300)

                    recent = ibt.results.tail(200).copy()
                    st.subheader("最近分时仓位")
                    st.area_chart(
                        recent.set_index("datetime")[["weight", "target_weight"]],
                        height=140,
                    )
                except Exception as e:
                    st.error(f"分时回测失败: {e}")


# ================================================================
# Tab 4: 自动调参
# ================================================================
with t4:
    st.subheader("自动调参引擎")
    st.caption("根据近期预测准确率自动调整模型权重和规则阈值")

    from src.auto_tuner import get_tuner, DEFAULT_PARAMS
    tuner = get_tuner()

    col1, col2 = st.columns(2)

    with col1:
        st.metric("累计预测", tuner.params["stats"]["total_predictions"])
        last_tune = tuner.params["stats"].get("last_tune") or "从未"
        st.metric("上次调参", str(last_tune)[:19])

        if st.button("手动触发调参", use_container_width=True):
            # 模拟一些验证数据（实际使用时应该用真实结果）
            import random
            for rule in ["rsi", "macd", "ema", "volume", "vwap", "streak", "nn"]:
                for _ in range(3):
                    pred = random.choice([-1, 1])
                    correct = random.random() < (0.6 if rule == "nn" else 0.55)
                    tuner.log_prediction("t0", rule, pred, pred if correct else -pred)
            tuner.tune()
            st.rerun()

    with col2:
        summary = tuner.get_summary()
        st.metric("NN 融合权重", f"{summary['nn_weight']:.0%}")

    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("规则权重")
        rw = summary["rule_weights"]
        df_rw = pd.DataFrame({"规则": list(rw.keys()), "权重": list(rw.values())})
        st.bar_chart(df_rw.set_index("规则"))

    with c2:
        st.subheader("自适应阈值")
        thr = summary["thresholds"]
        df_thr = pd.DataFrame({
            "参数": list(thr.keys()),
            "当前值": list(thr.values()),
            "默认值": [DEFAULT_PARAMS["t0"]["thresholds"].get(k, 0) for k in thr],
        })
        st.dataframe(df_thr.set_index("参数"), use_container_width=True)

    st.caption("以上参数由 AutoTuner 根据近期预测准确率自动维护，每天收盘后会自动调整一次。")


# ================================================================
# Tab 5: 历史记录
# ================================================================
with t5:
    st.subheader("预测历史")
    if st.session_state.history:
        hist = []
        for h in st.session_state.history[-50:]:
            hist.append({
                "代码": h.get("code", h.get("symbol", "?")),
                "类型": "T+0" if "intraday_pos" in h else "日线",
                "价格": h.get("close", "-"),
                "信号": h.get("signal", "?"),
                "得分": f"{h.get('score_normalized', h.get('score', 0)):+.3f}",
                "日期": str(h.get("datetime", h.get("date", "-")))[:19],
            })
        st.dataframe(pd.DataFrame(hist), use_container_width=True, hide_index=True)
        if st.button("清空记录"):
            st.session_state.history = []
    else:
        st.info("暂无预测记录，去 Tab 1/2 预测几只股票吧。")


# ================================================================
# 侧边栏：状态 & 快捷
# ================================================================
with st.sidebar:
    st.subheader("系统状态")

    # 模型文件
    models = {
        "日线 XGBoost": "outputs/models/xgboost_model.pkl",
        "日线分类器": "outputs/models/xgboost_model_clf.pkl",
        "T+0 神经网络": "outputs/models/t0_neural_model.pkl",
    }
    for name, path in models.items():
        ok = os.path.exists(path)
        st.text(f"{'✅' if ok else '❌'} {name}")

    st.divider()

    st.subheader("快速回测")
    bt_quick = st.text_area("股票代码（一行一个）", "600105\n603308\n000001",
                             height=100, key="bt_batch")
    if st.button("批量回测", use_container_width=True):
        codes = [c.strip().zfill(6) for c in bt_quick.split("\n") if c.strip()]
        for c in codes:
            with st.spinner(f"{c}..."):
                try:
                    from src.stock_backtest import StockWalkForward
                    bt = StockWalkForward(c, train_window=500, test_window=20)
                    bt.run()
                    m = bt.metrics
                    st.text(f"{c}: 准确率={m['direction_accuracy']:.1%} "
                            f"IC={m['rank_ic']:+.3f} "
                            f"收益={m['total_return']:+.2%}")
                except Exception as e:
                    st.text(f"{c}: 失败 - {e}")

    st.divider()
    st.subheader("监控股专项模型")
    st.caption("为 data/watchlist.json 中的股票单独训练日线模型。训练后日线预测会优先使用单股模型。")
    if st.button("训练监控池专项模型", use_container_width=True):
        try:
            from src.per_stock_model import train_watchlist_models
            with st.spinner("正在训练监控池专项模型，可能需要几分钟..."):
                trained = train_watchlist_models(days=1300)
            for meta in trained:
                s = meta.get("cv_summary", {})
                st.text(
                    f"{meta.get('code')}: acc={s.get('direction_accuracy', 0):.1%} "
                    f"IC={s.get('rank_ic', 0):+.3f} AUC={s.get('auc', 0) or 0:.3f}"
                )
        except Exception as e:
            st.error(f"专项模型训练失败: {e}")


st.divider()
st.caption("数据源: 腾讯/新浪 · 模型: XGBoost + MLP · 回测基于自身历史")
