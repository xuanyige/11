"""
多因子ML量化选股框架 - 回测可视化界面
======================================
用法: streamlit run app.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.dates as mdates

from src.backtester import Backtester
from config.settings import (
    DATA_PROCESSED_DIR, OUTPUT_MODELS_DIR, OUTPUT_FIGURES_DIR,
)

# ---- 页面配置 ----
st.set_page_config(
    page_title="量化选股回测平台",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- 中文字体 ----
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ================================================================
# 数据加载
# ================================================================
@st.cache_data
def load_data():
    """加载特征工程输出的处理数据。"""
    path = os.path.join(DATA_PROCESSED_DIR, "features_labeled.csv")
    df = pd.read_csv(path, dtype={"code": str})
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_resource
def load_model():
    """加载训练好的 XGBoost 模型。"""
    path = os.path.join(OUTPUT_MODELS_DIR, "xgboost_model.pkl")
    if os.path.exists(path):
        from src.ml_model import MLModel
        ml = MLModel()
        ml.load_model(path)
        return ml
    return None


# ================================================================
# 指标卡片
# ================================================================
def metric_card(label, value, delta=None, color=None):
    """自定义指标卡片。"""
    delta_str = f"<br><span style='color:{'green' if delta and float(delta.replace('%','').replace('+','')) > 0 else 'red'}'>{delta}</span>" if delta else ""
    st.markdown(
        f"""
        <div style="
            background: linear-gradient(135deg, #1e2130 0%, #2a2d3e 100%);
            border-radius: 12px;
            padding: 18px 16px;
            text-align: center;
            border: 1px solid #3a3d4e;
            margin: 4px 0;
        ">
            <div style="color: #8b8fa3; font-size: 12px; margin-bottom: 6px;">{label}</div>
            <div style="color: {color or '#e8eaed'}; font-size: 28px; font-weight: 700;">{value}</div>
            {delta_str}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ================================================================
# 绘制资金曲线
# ================================================================
def plot_equity_curve(metrics, bench_metrics=None):
    """资金曲线 + 回撤子图。"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8),
                                    gridspec_kw={"height_ratios": [3, 1]},
                                    sharex=True)

    equity = metrics["equity"]
    drawdown = metrics["drawdown"]
    dates = equity.index

    # 资金曲线
    ax1.plot(dates, equity / 1e6, color="#4fc3f7", linewidth=1.5, label="Strategy")
    ax1.fill_between(dates, 1.0, equity / 1e6, color="#4fc3f7", alpha=0.08)

    if bench_metrics is not None:
        bench_eq = bench_metrics["equity"]
        # align dates
        common_dates = equity.index.intersection(bench_eq.index)
        ax1.plot(common_dates, bench_eq.loc[common_dates] / 1e6,
                 color="#ff8a65", linewidth=1, linestyle="--", alpha=0.7,
                 label="Equal-Weight Benchmark")

    ax1.set_ylabel("Equity (¥M)", fontsize=12)
    ax1.set_title("Equity Curve", fontsize=14, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=10)
    ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("¥%.1fM"))
    ax1.grid(True, alpha=0.3)
    ax1.set_facecolor("#0f1119")

    # 回撤
    ax2.fill_between(dates, drawdown * 100, 0, color="#ef5350", alpha=0.6)
    ax2.plot(dates, drawdown * 100, color="#ef5350", linewidth=0.8)
    ax2.set_ylabel("Drawdown (%)", fontsize=12)
    ax2.set_xlabel("Date", fontsize=12)
    ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax2.grid(True, alpha=0.3)
    ax2.set_facecolor("#0f1119")

    # 日期格式
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.patch.set_facecolor("#0f1119")
    for ax in [ax1, ax2]:
        ax.tick_params(colors="#8b8fa3")
        for spine in ax.spines.values():
            spine.set_color("#3a3d4e")

    plt.tight_layout()
    return fig


# ================================================================
# 月度收益热力图
# ================================================================
def plot_monthly_heatmap(returns: pd.Series):
    """月度收益率热力图。"""
    returns = returns.dropna()
    if returns.empty:
        return None

    monthly = returns.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    monthly_table = pd.DataFrame({
        "year": monthly.index.year,
        "month": monthly.index.month,
        "return": monthly.values,
    })
    heatmap_data = monthly_table.pivot(index="year", columns="month", values="return")

    fig, ax = plt.subplots(figsize=(12, len(heatmap_data) * 0.6 + 1))
    cmap = plt.cm.RdYlGn

    im = ax.imshow(heatmap_data.values, cmap=cmap, aspect="auto",
                   vmin=-0.15, vmax=0.15)

    ax.set_xticks(range(12))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_yticks(range(len(heatmap_data.index)))
    ax.set_yticklabels(heatmap_data.index)

    for i in range(len(heatmap_data.index)):
        for j in range(12):
            val = heatmap_data.iloc[i, j]
            if not np.isnan(val):
                color = "white" if abs(val) > 0.08 else "black"
                ax.text(j, i, f"{val:.1%}", ha="center", va="center",
                        fontsize=9, color=color, fontweight="bold")

    ax.set_title("Monthly Returns Heatmap", fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.8, format=mticker.FuncFormatter(lambda x, _: f"{x:.0%}"))
    fig.patch.set_facecolor("#0f1119")
    ax.set_facecolor("#1e2130")
    ax.tick_params(colors="#8b8fa3")
    plt.tight_layout()
    return fig


# ================================================================
# 收益率分布
# ================================================================
def plot_return_distribution(returns: pd.Series):
    """日收益率分布直方图。"""
    returns = returns.dropna()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(returns * 100, bins=60, color="#4fc3f7", edgecolor="#2a2d3e",
            alpha=0.8, density=True)
    ax.axvline(0, color="#ef5350", linewidth=1, linestyle="--")
    ax.axvline(returns.mean() * 100, color="#66bb6a", linewidth=1.5,
               linestyle="-", label=f"Mean: {returns.mean():.4%}")
    ax.set_xlabel("Daily Return (%)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Daily Returns Distribution", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.patch.set_facecolor("#0f1119")
    ax.set_facecolor("#0f1119")
    ax.tick_params(colors="#8b8fa3")
    for spine in ax.spines.values():
        spine.set_color("#3a3d4e")
    plt.tight_layout()
    return fig


# ================================================================
# 主体
# ================================================================
def main():
    # ---- 标题 ----
    st.markdown("""
    <div style="text-align: center; padding: 20px 0 10px 0;">
        <h1 style="font-size: 2.2rem; margin: 0;">
            📈 多因子ML量化选股回测平台
        </h1>
        <p style="color: #8b8fa3; font-size: 1rem;">
            XGBoost + CSI 300 · Top-K Equal-Weight Strategy
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ---- 加载数据 ----
    df = load_data()
    model = load_model()

    # ---- 侧边栏 ----
    with st.sidebar:
        st.markdown("### ⚙️ 策略参数")

        n_stocks = df['code'].nunique()
        top_k = st.slider("Top-K 持仓数", 1, max(1, n_stocks), min(10, n_stocks),
                          help="每日持有预测得分最高的 K 只股票")
        if top_k >= n_stocks:
            st.warning(
                f"⚠️ Top-K ({top_k}) >= 股票总数 ({n_stocks})，"
                f"每�天会持有全部股票，策略等同于等权基准。"
                "建议：下载更多股票或减小 Top-K。"
            )
        initial_cash = st.number_input("初始资金 (¥)", 100_000, 100_000_000,
                                       1_000_000, step=100_000, format="%d")
        rebalance_freq = st.selectbox("调仓频率", [1, 5, 10, 20],
                                      index=0, format_func=lambda x: f"{x} 天")
        commission = st.slider("手续费 (%)", 0.0, 0.5, 0.03, step=0.01) / 100
        slippage = st.slider("滑点 (%)", 0.0, 0.3, 0.01, step=0.01) / 100

        st.divider()

        st.markdown("### 🔮 预测来源")
        pred_source = st.radio(
            "选择预测值",
            ["model", "future_return", "random"],
            format_func={
                "model": "XGBoost 模型预测",
                "future_return": "完美先见 (策略上限)",
                "random": "随机 (策略下限)",
            }.get,
        )

        st.divider()

        st.markdown("### 📊 数据概览")
        st.metric("回测股票", f"{df['code'].nunique()} 只")
        st.metric("回测天数", f"{df['date'].nunique()} 天")
        st.metric("日期范围", f"{df['date'].min().date()} ~ {df['date'].max().date()}")

        if model is not None:
            st.divider()
            st.success("✅ XGBoost 模型已加载")
        else:
            st.warning("⚠️ 未找到模型文件")

        st.divider()
        run_btn = st.button("🚀 开始回测", type="primary", use_container_width=True)

    # ---- 主面板 ----
    if not run_btn:
        st.info("👈 配置参数后，点击 **开始回测** 按钮。")
        st.markdown("""
        ### 使用说明
        1. 在左侧边栏调整策略参数
        2. 选择预测来源（模型预测 / 完美先见 / 随机）
        3. 点击 **开始回测** 查看结果
        """)
        return

    # ---- 准备预测值 ----
    if pred_source == "model":
        if model is None:
            st.error("模型文件不存在，请先训练模型。")
            return
        df["prediction"] = model.predict(df)
        pred_label = "XGBoost Model Predictions"
    elif pred_source == "future_return":
        df["prediction"] = df["future_return"]
        pred_label = "Perfect Foresight (Upper Bound)"
    else:
        np.random.seed(42)
        df["prediction"] = np.random.randn(len(df)) * 0.01
        pred_label = "Random (Lower Bound)"

    # ---- 运行回测 ----
    bt = Backtester(
        top_k=top_k,
        initial_cash=initial_cash,
        rebalance_freq=rebalance_freq,
        commission=commission,
        slippage=slippage,
    )

    with st.spinner("正在运行回测..."):
        metrics = bt.run(df, prediction_col="prediction")

    if not metrics:
        st.error("回测失败，请检查数据。")
        return

    # ---- 基准 ----
    close_matrix, _ = bt.prepare_data(df, "prediction")
    bench = bt.benchmark(close_matrix)

    # ================================================================
    # 指标卡片
    # ================================================================
    st.markdown("### 📊 核心指标")
    cols = st.columns(8)

    card_data = [
        ("年化收益率", f"{metrics['cagr']:.2%}", None, None),
        ("夏普比率", f"{metrics['sharpe_ratio']:.2f}", None,
         "#66bb6a" if metrics['sharpe_ratio'] > 0 else "#ef5350"),
        ("最大回撤", f"{metrics['max_drawdown']:.2%}", None, "#ef5350"),
        ("Calmar", f"{metrics['calmar_ratio']:.2f}", None, None),
        ("胜率", f"{metrics['win_rate']:.2%}", None, None),
        ("盈亏比", f"{metrics['profit_loss_ratio']:.2f}", None, None),
        ("年化波动", f"{metrics['annual_volatility']:.2%}", None, None),
        ("回测年数", f"{metrics['n_years']}", None, None),
    ]

    for col, (label, value, _, color) in zip(cols, card_data):
        with col:
            metric_card(label, value, color=color)

    # 对比基准
    st.markdown("")
    cols2 = st.columns(4)
    with cols2[0]:
        delta = metrics['cagr'] - bench['cagr']
        metric_card("超额收益 (vs 等权基准)", f"{delta:.2%}",
                    color="#66bb6a" if delta > 0 else "#ef5350")
    with cols2[1]:
        metric_card("基准年化收益", f"{bench['cagr']:.2%}")
    with cols2[2]:
        metric_card("基准最大回撤", f"{bench['max_drawdown']:.2%}")
    with cols2[3]:
        metric_card("最终权益", f"¥{metrics['final_equity']:,.0f}",
                    f"{(metrics['final_equity']/initial_cash - 1):.2%}")

    # ================================================================
    # 图表
    # ================================================================
    st.divider()
    st.markdown("### 📈 资金曲线")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["资金曲线", "月度热力图", "收益率分布", "交易记录"]
    )

    with tab1:
        fig = plot_equity_curve(metrics, bench_metrics=bench)
        st.pyplot(fig)
        plt.close(fig)

    with tab2:
        fig2 = plot_monthly_heatmap(metrics["returns"])
        if fig2:
            st.pyplot(fig2)
            plt.close(fig2)
        else:
            st.info("数据不足，无法生成月度热力图。")

    with tab3:
        fig3 = plot_return_distribution(metrics["returns"])
        st.pyplot(fig3)
        plt.close(fig3)

    with tab4:
        if bt.trade_log is not None and not bt.trade_log.empty:
            st.dataframe(
                bt.trade_log.tail(30).sort_values("date", ascending=False),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "date": "日期",
                    "n_holdings": "持仓数",
                    "holdings": "持仓股票",
                    "weights": "权重",
                },
            )
        else:
            st.info("暂无交易记录。")

    # ================================================================
    # 特征重要性
    # ================================================================
    fi_path = os.path.join(OUTPUT_FIGURES_DIR, "feature_importance.png")
    if os.path.exists(fi_path):
        st.divider()
        st.markdown("### 🔍 特征重要性")
        st.image(fi_path, use_container_width=True)


if __name__ == "__main__":
    main()
