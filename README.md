# 多因子 ML 量化选股框架

## 项目结构

```
stock_strategy/
├── run.py                  # 一键启停
├── dashboard.py            # Streamlit 控制台 (端口 8502)
├── .env                    # 飞书凭证
├── config/settings.py      # 全局配置
├── src/
│   ├── data_loader.py      # ① 数据获取 (腾讯/东方财富)
│   ├── feature_engine.py   # ② 因子预处理 + 标签生成
│   ├── ml_model.py         # ③ XGBoost 双模型训练
│   ├── backtester.py       # ④ 向量化回测
│   ├── stock_predictor.py  # 日线个股预测器
│   ├── stock_backtest.py   # 个股滚动回测
│   ├── t0_predictor.py     # T+0 日内预测器 (规则 + NN)
│   ├── t0_neural.py        # T+0 神经网络训练
│   ├── t0_monitor.py       # T+0 监控引擎
│   ├── sentiment.py        # 新闻情绪因子
│   ├── feishu_bot.py       # 飞书机器人
│   └── notifier.py         # 飞书 Webhook 推送
├── outputs/models/         # 训练好的模型文件
└── data/                   # 原始 + 处理后数据
```

---

## 一、快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置飞书（可选，机器人功能需要）

在项目根目录创建 `.env`：

```
FEISHU_APP_ID=cli_xxxxx
FEISHU_APP_SECRET=xxxxx
FEISHU_WEBHOOK=https://open.feishu.cn/open-apis/bot/v2/hook/xxxxx
```

飞书应用创建：https://open.feishu.cn → 企业自建应用 → 添加机器人能力 → 开通权限 → 发布。

### 3. 启动服务

```bash
python run.py start       # 启动全部
python run.py restart     # 重启全部
python run.py stop        # 停止全部
python run.py status      # 查看状态
```

- **控制台**：浏览器访问 http://localhost:8502
- **飞书机器人**：后台自动运行，轮询群消息

---

## 二、功能说明

### Tab 1：日线股票预测

**原理**：XGBoost 双模型（回归 + 分类），基于沪深 300 截面数据，预测个股未来 5 日涨跌。

- **回归模型**：预测涨幅/跌幅幅度
- **分类模型**：预测上涨概率
- **截面排名**：在沪深 300 中排第几

**用法**：输入/选择 6 位代码 → 点击「开始预测」。非沪深 300 成分股会自动下载实时数据。

**训练数据**：沪深 300 成分股，5 年日线，60 天滚动训练。

---

### Tab 2：T+0 日内预测

**原理**：5 分钟 K 线 + 技术指标 + 神经网络，预测未来 30 分钟方向。

**逐笔成交近似单数差**：T+0 预测会额外拉取腾讯逐笔成交，构造免费接口可用的近似因子：

```
近似单数差 = 卖盘成交笔数 - 买盘成交笔数
主动金额差 = 买盘成交金额 - 卖盘成交金额
大单金额差 = 买盘大单成交金额 - 卖盘大单成交金额
```

说明：免费接口拿不到 Level-2 原始委托单数量，所以这里是逐笔成交近似值，不等同于券商/行情软件里的精确单数差。
每次 T+0 查询会把该快照保存到 `data/cache/order_flow/`；后续执行神经网络重训时，这些 `of_*` 特征会作为输入进入 T+0 NN。

```bash
python src/t0_neural.py train
```

**双引擎架构**：

```
最终得分 = 规则得分 × 70% + 神经网络得分 × 30%
```

**规则引擎**（18 个指标）：
| 类别 | 指标 | 自适应阈值 |
|------|------|------|
| 超买超卖 | RSI(14) | 默认 <22 / >78 |
| 趋势 | MACD 金叉死叉、EMA 排列 | 多周期共振 |
| 量价 | 量比、VWAP 乖离 | 默认 >3x / >3.5% |
| 位置 | 日内高低点、连涨连跌 | 默认 <12% / >6 根 |
| 跨周期 | 5min vs 15min vs 30min | RSI 背离、MACD 共振 |

**阈值自适应**：根据近期触发准确率自动调整。准确率低 → 收紧阈值；高 → 放宽。

**用法**：输入代码 → 点击「T+0 预测」。约 6 秒/只。

---

### Tab 3：个股滚动回测

**原理**：Walk-Forward 验证——用股票自身历史数据训练，滚动预测，评估模型是否对该股有效。

```
训练期 (500 天) → 预测期 (20 天) → 向前滚动 → 重复
```

**策略**：模型预测 5 日收益 > 0 → 满仓；< 0 → 空仓。

**核心指标**：

| 指标 | 含义 | 判断标准 |
|------|------|------|
| 方向准确率 | 预测方向正确的比例 | >55% 有效 |
| Rank IC | 预测与实际排序相关性 | >0.05 正向 |
| 策略收益 | 模型择时累计收益 | vs 买入持有 |
| 最大回撤 | 策略最大亏损 | 越低越好 |

**用法**：输入代码 + 日期范围 → 点击「开始回测」。
也可以在控制台使用“分时风险控制回测”，它会在默认持有基础上用 5 分钟规则信号盘中降仓/恢复，默认只回测最近 20-120 个交易日，避免耗时过长。
分时回测提供“保守/均衡”两种模式；如果多数股票超额收益为负，应优先查看“分时诊断”：

- 弱信号后 1/3 根 K 线仍上涨：说明弱信号预测不准
- 降仓 K 线均值为正：说明规则错杀上涨段
- 错过上涨大于避开下跌：说明降仓过度
- 信号有效但收益差：通常是恢复仓位太慢或交易成本/执行参数问题

**特征**：21 个量价因子 + 新闻情绪因子，时序滚动标准化，2 年数据。

---

### 飞书机器人

**原理**：每 10 秒轮询飞书群消息，提取 6 位股票代码，调用预测引擎，回复交互卡片。内置后台监控线程，交易时段自动扫描监控池。

**预测命令**：

| 消息 | 功能 |
|------|------|
| `603308` | 日线预测 |
| `t0 603308` | T+0 日内预测 |
| `600519 000001` | 同时多只 |

**监控命令**：

| 消息 | 功能 |
|------|------|
| `监控 600105` | 添加个股到监控池 |
| `监控 600105 000001` | 批量添加监控 |
| `取消监控 600105` | 移除个股监控 |
| `监控列表` | 查看当前监控池 |
| `monitor 600105` | 英文等效命令 |
| `unmonitor 600105` | 英文等效命令 |

**监控机制**：后台线程在交易时段（9:30-11:30, 13:00-15:00）每 5 分钟扫描一次监控池。使用完整 T+0 预测引擎（规则+神经网络融合），**仅在综合信号为「强烈买入」或「强烈卖出」时**推送告警卡片，同方向不重复推送。

---

## 三、技术细节

### 数据源

| 来源 | 用途 | 稳定性 |
|------|------|------|
| 腾讯 (`stock_zh_a_hist_tx`) | 日线 OHLCV | ✅ 稳定 |
| 东方财富 (`stock_zh_a_hist`) | 日线+换手率 | ❌ 间歇阻断 |
| 新浪 (`stock_zh_a_minute`) | 5 分钟 K 线 | ✅ 稳定 |

### 因子清单（日线：19 个）

```
价格类: open_gap, pct_change, change, amplitude
指标类: macd, macd_signal, macd_diff, rsi
均线类: ema12, ema26, ema50, ema12_bias, ema26_bias, ema50_bias
量价类: volume_ratio, volume_ma5
情绪类: sentiment, sentiment_change
```

### XGBoost 训练参数

```
learning_rate: 0.05, max_depth: 5
n_estimators: 500, subsample: 0.8
TimeSeriesSplit: 3 折, 防未来泄露
```

### 神经网络结构 (T+0)

```
输入: 51 维特征 (17 指标 × 3 统计量)
隐藏层: 128 → 64 → 32
输出: 2 分类 (涨/跌概率)
训练: 11,346 样本, 4 只股票, 300 epochs
AUC: 0.56
```

---

## 四、常用命令速查

```bash
# 服务管理
python run.py start|stop|restart|status

# 控制台
streamlit run dashboard.py --server.port 8502

# 个股回测
python src/stock_backtest.py 603308

# 轻量分时风险控制回测
python src/intraday_backtest.py 603308 60

# 训练监控池单股专项日线模型
python scripts/train_per_stock.py
python scripts/train_per_stock.py 603308 600330

# 训练单股 T+0 规则阈值（通过质量门槛后自动被 T+0 预测读取）
python scripts/train_rule_thresholds.py 603308 600330 --lookback-days 120 --trials 120

# StockMixer-lite 日线横截面精排模型（离线对照，不自动接入实盘提醒）
python scripts/train_stock_mixer.py --objective rank_regression --epochs 8 --lookback 16 --cv-splits 3

# XGBoost + StockMixer 离线融合评估
python scripts/evaluate_ensemble.py --xgb-weight 0.7 --stock-mixer-weight 0.3 --sm-epochs 8 --weight-grid 0,0.25,0.5,0.7,0.85,1

# T+0 预测
python src/t0_predictor.py          # 默认 600105

# 神经网络重训
python src/t0_neural.py train       # 训练模式
python src/t0_neural.py 603308      # 预测模式

# 飞书监控
python src/t0_monitor.py 603308 600105

# 飞书机器人
python src/feishu_bot.py

# 新闻情绪测试
python src/sentiment.py
```

---

## 五、模型优化方向落地

当前训练流水线已从“单纯预测未来 5 日收益回归”升级为“候选池内强势精排”：

### 1. 预测目标

`FeatureEngine` 默认使用：

```bash
--label-type top20
```

含义是预测股票未来 5 日收益是否进入当日截面 Top 20%。也支持：

| 参数 | 含义 |
|------|------|
| `top20` | 未来 N 日是否进入收益 Top 20%，默认 |
| `relative` | 是否跑赢截面平均收益 |
| `trinary` | 三分类：弱势 / 震荡 / 强势 |
| `trade_segment` | 是否触发可交易上涨段 |
| `regression` | 兼容旧版超额收益回归 |

示例：

```bash
python scripts/main.py --stage 3 --label-type top20
python scripts/main.py --stage 3 --label-type trinary
```

### 2. 板块和资金流特征

特征工程会自动加入：

- 板块/市场段涨幅
- 板块涨幅排名
- 板块成交额放大
- 板块上涨家数比例
- 板块资金流代理
- 个股在板块内排名
- 个股强于板块的相对动量

如果原始数据有 `industry` 或 `sector` 字段，会优先使用；否则使用代码市场段作为稳定代理，避免用今天的东方财富板块成分回填历史造成未来函数。

### 3. 市场状态分层

新增市场状态特征：

- 市场等权收益
- 全市场上涨家数比例
- 涨停家数
- 成交额放大
- 20 日波动率
- 20/60 日市场代理均线状态
- `market_regime`: 强势 / 震荡 / 弱势

### 4. 候选池精排

训练默认启用候选池过滤，只在可交易、活跃、板块不弱、趋势不差的样本内训练和排序：

```bash
python scripts/main.py --stage 3
```

如需退回全样本训练：

```bash
python scripts/main.py --stage 3 --no-candidate-only
```

### 5. 新评价指标

训练交叉验证现在会输出：

- Rank IC / ICIR
- Top 3/5/10 未来平均收益
- Top 3/5/10 胜率
- Precision@3/5/10
- 分类 Accuracy / AUC

`Backtester.evaluate_topk_events(...)` 可单独评价“每天只提醒 Top K”的实际效果。

### 6. 模型层优化

当前已加入：

- XGBoost 分类 / 三分类 / 回归自动识别
- 时间衰减样本权重，默认最近一年权重更高
- 高置信输出阈值写入模型元数据
- `T0MetaLabeler`，用于把 T+0 买点事件标注成“值得跟 / 不值得跟”

可调参数：

```bash
python scripts/main.py --stage 3 --decay-halflife 252 --min-signal-proba 0.60
```
