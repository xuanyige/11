"""
全局配置模块
============
集中管理路径、数据参数、模型参数等。
"""

import os
from datetime import datetime

# ---- 项目根目录 ----
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---- 路径配置 ----
DATA_RAW_DIR = os.path.join(ROOT_DIR, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(ROOT_DIR, "data", "processed")
OUTPUT_MODELS_DIR = os.path.join(ROOT_DIR, "outputs", "models")
OUTPUT_FIGURES_DIR = os.path.join(ROOT_DIR, "outputs", "figures")

# ---- 数据参数 ----
STOCK_POOL = "000906"            # 中证800指数代码（沪深300+中证500），稀释幸存者偏差
START_DATE = "20200101"          # 数据起始日期
END_DATE = os.getenv("END_DATE", datetime.now().strftime("%Y%m%d"))  # 默认到今天
ADJUST_TYPE = "qfq"              # 复权方式: qfq=前复权, hfq=后复权, None=不复权

# ---- 因子配置 ----
FACTOR_LIST = [
    "pe",          # 市盈率
    "pb",          # 市净率
    "turnover",    # 换手率
    "macd",        # MACD指标
    "rsi",         # RSI指标
    "volume_ratio",# 量比
]

# ---- 标签配置 ----
FORWARD_PERIOD = 5               # 未来N天收益率作为预测目标
LABEL_TYPE = "regression"        # regression 或 classification

# ---- 回测参数 ----
TOP_K = 10                       # 做多预测得分最高的K只股票
INITIAL_CASH = 1_000_000         # 初始资金

# 确保所需目录存在
for _dir in [DATA_RAW_DIR, DATA_PROCESSED_DIR, OUTPUT_MODELS_DIR, OUTPUT_FIGURES_DIR]:
    os.makedirs(_dir, exist_ok=True)
