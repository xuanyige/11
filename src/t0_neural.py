# -*- coding: utf-8 -*-
"""
T+0 神经网络预测器 v3
=====================
- TCN (时间卷积网络) 替换 MLP，捕获时序依赖
- 小波去噪预处理 5 分钟 K 线
- 标签阈值从 0.3% 提升到 0.5%（覆盖交易摩擦成本）
- Meta-learner 动态融合权重（替代固定 70/30）

用法:
  训练: python src/t0_neural.py train
  预测: python src/t0_neural.py 600105
"""

import os, sys, time, pickle, logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.linear_model import LogisticRegression

os.environ.setdefault("NO_PROXY", "*")
os.environ.setdefault("no_proxy", "*")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("t0_neural")

# ---- 小波去噪 (可选依赖) ----
try:
    import pywt
    HAS_WAVELET = True
except ImportError:
    HAS_WAVELET = False
    log.warning("pywt 未安装，跳过高频去噪。pip install PyWavelets")

# ---- PyTorch (TCN 必需) ----
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    log.warning("torch 未安装，回退到 sklearn MLP。pip install torch")


LOOKBACK = 60       # 回溯 60 根 5min K 线
FORWARD = 6         # 预测 6 根 (30 分钟)
THRESHOLD = 0.005   # 涨幅 > 0.5% (覆盖印花税+佣金+滑点)

TRAIN_SYMBOLS = [
    "000001", "600519", "000858", "601318", "600036",
    "600900", "601166", "600276", "300750", "002415",
    "600105",
]

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "outputs", "models")


# ================================================================
# 1. TCN 模块
# ================================================================
class Chomp1d(nn.Module):
    """裁切 padding 使输入输出等长。"""
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    """TCN 残差块：两层膨胀卷积 + 残差连接。"""
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, dropout=0.2):
        super().__init__()
        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.bn1 = nn.BatchNorm1d(n_outputs)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.bn2 = nn.BatchNorm1d(n_outputs)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.conv1(x)
        out = self.chomp1(out)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.dropout1(out)

        out = self.conv2(out)
        out = self.chomp2(out)
        out = self.bn2(out)
        out = self.relu2(out)
        out = self.dropout2(out)

        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCN(nn.Module):
    """
    时间卷积网络。
    num_channels: 每层输出通道数，例如 [64, 64, 64, 32]
    膨胀率按 2^n 递增: 1, 2, 4, 8, ...
    """
    def __init__(self, input_size, num_channels, kernel_size=3, dropout=0.2, num_classes=2):
        super().__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation = 2 ** i
            in_ch = input_size if i == 0 else num_channels[i - 1]
            out_ch = num_channels[i]
            layers.append(TemporalBlock(in_ch, out_ch, kernel_size,
                                        stride=1, dilation=dilation, dropout=dropout))
        self.network = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(num_channels[-1], num_classes)

    def forward(self, x):
        # x: (batch, features, time)
        out = self.network(x)
        out = self.pool(out).squeeze(-1)
        return self.fc(out)


# ================================================================
# 2. 小波去噪
# ================================================================
def _wavelet_denoise(series: np.ndarray, wavelet="db4", level=2) -> np.ndarray:
    """小波软阈值去噪：去除 5 分钟级别高频噪声，保留趋势。"""
    if not HAS_WAVELET or len(series) < 2 ** (level + 1):
        return series
    try:
        coeffs = pywt.wavedec(series, wavelet, level=level)
        # 对最细尺度的细节系数做软阈值
        sigma = np.median(np.abs(coeffs[-1])) / 0.6745
        threshold = sigma * np.sqrt(2 * np.log(len(series)))
        coeffs_denoised = [coeffs[0]]  # 近似系数保留
        for c in coeffs[1:]:
            coeffs_denoised.append(pywt.threshold(c, threshold, mode="soft"))
        return pywt.waverec(coeffs_denoised, wavelet)[:len(series)]
    except Exception:
        return series


def denoise_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """对 OHLC 四条线分别做小波去噪。"""
    if not HAS_WAVELET:
        return df
    df = df.copy()
    for col in ["open", "high", "low", "close"]:
        if col in df.columns:
            vals = df[col].dropna().values
            if len(vals) >= 16:
                df[col] = _wavelet_denoise(vals, wavelet="db4", level=2)
    return df


# ================================================================
# 3. 特征构建
# ================================================================
FEATURE_COLS = None


def build_features(t0, denoise: bool = True) -> tuple:
    """从 T+0 DataFrame 构建 (样本, 特征, 时间) 特征矩阵。"""
    global FEATURE_COLS
    from src.t0_predictor import T0Predictor
    t0.compute_all()

    df = t0.df.copy()
    try:
        from src.order_flow import attach_order_flow_features
        df = attach_order_flow_features(df, t0.symbol)
    except Exception as e:
        log.warning("order flow feature attach skipped for %s: %s", getattr(t0, "symbol", "?"), e)

    if denoise:
        df = denoise_ohlc(df)
        # 去噪后重新计算指标
        t0_denoised = T0Predictor(lookback_days=60)
        t0_denoised.symbol = t0.symbol
        t0_denoised.df = df
        t0_denoised._build_multiframe()
        t0_denoised.compute_all()
        df = t0_denoised.df
        try:
            from src.order_flow import attach_order_flow_features
            df = attach_order_flow_features(df, t0.symbol)
        except Exception:
            pass

    excluded = ("datetime", "open", "high", "low", "volume", "amount",
                "cum_pv", "cum_vol", "prev_macd_diff", "up",
                "day_high", "day_low", "consecutive_up", "consecutive_down",
                "vol_ma20", "vwap", "close")
    if FEATURE_COLS is None:
        FEATURE_COLS = tuple(c for c in df.columns if c not in excluded)
    feat_cols = [c for c in FEATURE_COLS if c in df.columns]

    n = len(df)
    X_list, y_list = [], []
    close = df["close"].values

    for i in range(LOOKBACK, n - FORWARD):
        future = close[i + FORWARD]
        current = close[i]
        if current <= 0:
            continue
        ret = (future - current) / current

        window = df.iloc[i - LOOKBACK : i]
        if len(window) < LOOKBACK:
            continue

        feats = []
        for col in feat_cols:
            vals = window[col].dropna().values
            if len(vals) < 5:
                feats.extend([0.0] * LOOKBACK)
                continue
            # 保留完整的时间序列，供 TCN 学习时序模式
            padded = np.zeros(LOOKBACK)
            padded[-len(vals):] = vals[-LOOKBACK:]
            feats.extend(padded.tolist())

        X_list.append(feats)
        y_list.append(1 if ret > THRESHOLD else 0)

    X = np.array(X_list, dtype=np.float64)
    y = np.array(y_list)
    valid = np.isfinite(X).all(axis=1) & np.isfinite(y)
    return X[valid], y[valid], feat_cols


# ================================================================
# 4. 模型类
# ================================================================
class T0NeuralModel:
    def __init__(self):
        self.model = None       # TCN (PyTorch) or MLP (sklearn fallback)
        self.model_type = None  # "tcn" or "mlp"
        self.scaler = StandardScaler()
        self.n_features = None
        self.feature_cols = None

    def train(self, symbols=None, save=True, epochs=200, batch_size=128, lr=0.001):
        global FEATURE_COLS
        FEATURE_COLS = None
        symbols = symbols or TRAIN_SYMBOLS
        all_X, all_y = [], []
        feat_cols = None

        for sym in symbols:
            log.info(f"Training data: {sym}")
            try:
                from src.t0_predictor import T0Predictor
                t0 = T0Predictor(lookback_days=60)
                t0.load_data(sym)
                X, y, fc = build_features(t0, denoise=HAS_WAVELET)
                all_X.append(X)
                all_y.append(y)
                if feat_cols is None:
                    feat_cols = fc
                log.info(f"  {sym}: {len(X)} samples, up={y.mean():.1%}")
            except Exception as e:
                log.warning(f"  {sym} skip: {e}")
            time.sleep(0.5)

        X = np.vstack(all_X)
        y = np.hstack(all_y)
        valid = np.isfinite(X).all(axis=1) & np.isfinite(y)
        X, y = X[valid], y[valid]
        log.info(f"Total: {len(X)} samples, {X.shape[1]} features, up={y.mean():.1%}")

        if len(X) < 500:
            raise RuntimeError(f"Not enough samples: {len(X)}")

        self.n_features = X.shape[1]
        self.feature_cols = feat_cols
        X_scaled = self.scaler.fit_transform(X)

        # TimeSeries CV
        tscv = TimeSeriesSplit(n_splits=2)
        cv_results = []

        if HAS_TORCH:
            self.model_type = "tcn"
            n_features_per_step = X.shape[1] // LOOKBACK

            for fold, (ti, vi) in enumerate(tscv.split(X_scaled)):
                Xt = torch.FloatTensor(X_scaled[ti]).reshape(-1, n_features_per_step, LOOKBACK)
                yt = torch.LongTensor(y[ti])
                Xv = torch.FloatTensor(X_scaled[vi]).reshape(-1, n_features_per_step, LOOKBACK)
                yv = torch.LongTensor(y[vi])

                loader = DataLoader(TensorDataset(Xt, yt), batch_size=batch_size, shuffle=True)

                model = TCN(input_size=n_features_per_step,
                            num_channels=[64, 64, 64, 32],
                            kernel_size=3, dropout=0.2, num_classes=2)
                opt = optim.Adam(model.parameters(), lr=lr)
                loss_fn = nn.CrossEntropyLoss()

                model.train()
                for ep in range(epochs):
                    total_loss = 0
                    for bx, by in loader:
                        opt.zero_grad()
                        loss = loss_fn(model(bx), by)
                        loss.backward()
                        opt.step()
                        total_loss += loss.item()
                    if (ep + 1) % 50 == 0:
                        log.info(f"  Fold {fold+1} ep {ep+1}: loss={total_loss/len(loader):.4f}")

                model.eval()
                with torch.no_grad():
                    logits = model(Xv)
                    probs = torch.softmax(logits, dim=1)[:, 1].numpy()
                    preds = logits.argmax(dim=1).numpy()

                acc = accuracy_score(y[vi], preds)
                auc = roc_auc_score(y[vi], probs)
                cv_results.append({"acc": acc, "auc": auc})
                log.info(f"  Fold {fold+1}: acc={acc:.2%}, auc={auc:.4f}")

            # Final TCN
            Xt_final = torch.FloatTensor(X_scaled).reshape(-1, n_features_per_step, LOOKBACK)
            yt_final = torch.LongTensor(y)
            loader_final = DataLoader(TensorDataset(Xt_final, yt_final),
                                      batch_size=batch_size, shuffle=True)

            self.model = TCN(input_size=n_features_per_step,
                             num_channels=[64, 64, 64, 32],
                             kernel_size=3, dropout=0.2, num_classes=2)
            opt = optim.Adam(self.model.parameters(), lr=lr)
            loss_fn = nn.CrossEntropyLoss()
            self.model.train()
            for ep in range(epochs + 100):
                total_loss = 0
                for bx, by in loader_final:
                    opt.zero_grad()
                    loss = loss_fn(self.model(bx), by)
                    loss.backward()
                    opt.step()
                    total_loss += loss.item()
        else:
            # sklearn MLP 回退
            self.model_type = "mlp"
            from sklearn.neural_network import MLPClassifier
            log.info("Using sklearn MLPClassifier (fallback)")

            for fold, (ti, vi) in enumerate(tscv.split(X_scaled)):
                m = MLPClassifier(hidden_layer_sizes=(128, 64, 32),
                                  activation="relu", solver="adam", alpha=0.0005,
                                  batch_size=256, learning_rate_init=0.001,
                                  max_iter=300, early_stopping=True,
                                  validation_fraction=0.1, random_state=42)
                m.fit(X_scaled[ti], y[ti])
                yp = m.predict(X_scaled[vi])
                yprob = m.predict_proba(X_scaled[vi])[:, 1]
                cv_results.append({
                    "acc": accuracy_score(y[vi], yp),
                    "auc": roc_auc_score(y[vi], yprob),
                })

            self.model = MLPClassifier(hidden_layer_sizes=(128, 64, 32),
                                       activation="relu", solver="adam", alpha=0.0005,
                                       batch_size=256, learning_rate_init=0.001,
                                       max_iter=500, early_stopping=True,
                                       validation_fraction=0.1, random_state=42)
            self.model.fit(X_scaled, y)

        if save and self.model is not None:
            os.makedirs(MODEL_DIR, exist_ok=True)
            path = os.path.join(MODEL_DIR, "t0_neural_model.pkl")
            with open(path, "wb") as f:
                pickle.dump({
                    "model": self.model,
                    "model_type": self.model_type,
                    "scaler": self.scaler,
                    "n_features": self.n_features,
                    "feature_cols": self.feature_cols,
                }, f)
            log.info(f"Saved: {path} (type={self.model_type})")

        return {
            "samples": len(X), "features": self.n_features,
            "up_ratio": y.mean(),
            "cv_acc": np.mean([s["acc"] for s in cv_results]) if cv_results else 0,
            "cv_auc": np.mean([s["auc"] for s in cv_results]) if cv_results else 0,
            "model_type": self.model_type,
        }

    def load(self, path=None):
        path = path or os.path.join(MODEL_DIR, "t0_neural_model.pkl")
        with open(path, "rb") as f:
            d = pickle.load(f)
        self.model = d["model"]
        self.model_type = d.get("model_type")
        self.scaler = d["scaler"]
        self.n_features = d["n_features"]
        self.feature_cols = d.get("feature_cols", None)
        if self.model_type is None:
            # 旧版模型是 17 个指标 * mean/std/last = 51 维的 MLP。
            self.model_type = "legacy_mlp" if self.feature_cols and self.n_features == len(self.feature_cols) * 3 else "mlp"
        global FEATURE_COLS
        if self.feature_cols is not None:
            FEATURE_COLS = self.feature_cols
        log.info(f"Loaded: {path} (type={self.model_type})")

    def predict(self, t0) -> dict:
        if self.model is None:
            raise RuntimeError("Not trained")

        from src.t0_predictor import T0Predictor
        t0.compute_all()
        df = t0.df
        try:
            from src.order_flow import attach_order_flow_features
            df = attach_order_flow_features(df, t0.symbol)
        except Exception as e:
            log.warning("order flow feature attach skipped for predict %s: %s", getattr(t0, "symbol", "?"), e)

        if df is None or len(df) < LOOKBACK + 10:
            return {"error": "Not enough bars"}

        global FEATURE_COLS
        if FEATURE_COLS is None:
            FEATURE_COLS = self.feature_cols
        cols = [c for c in (FEATURE_COLS or []) if c in df.columns]
        if not cols:
            return {"error": "No matching feature columns"}

        i = len(df) - 1
        window = df.iloc[i - LOOKBACK : i]

        if self.n_features == len(cols) * 3:
            # 兼容旧版 MLP: 每个指标取 mean/std/last 三个统计量。
            feats = []
            for col in cols:
                vals = pd.to_numeric(window[col], errors="coerce").dropna().values
                if len(vals) == 0:
                    feats.extend([0.0, 0.0, 0.0])
                else:
                    feats.extend([
                        float(np.mean(vals)),
                        float(np.std(vals)),
                        float(vals[-1]),
                    ])
        else:
            feats = []
            for col in cols:
                vals = window[col].dropna().values
                if len(vals) < 5:
                    feats.extend([0.0] * LOOKBACK)
                    continue
                padded = np.zeros(LOOKBACK)
                padded[-len(vals):] = vals[-LOOKBACK:]
                feats.extend(padded.tolist())

        X = np.array(feats, dtype=np.float64).reshape(1, -1)

        if X.shape[1] != self.n_features:
            return {"error": f"Feature mismatch: {X.shape[1]} vs {self.n_features}"}

        X_scaled = self.scaler.transform(X)

        if self.model_type == "tcn" and HAS_TORCH:
            n_feat = self.n_features // LOOKBACK
            X_t = torch.FloatTensor(X_scaled).reshape(1, n_feat, LOOKBACK)
            self.model.eval()
            with torch.no_grad():
                prob = torch.softmax(self.model(X_t), dim=1)[0, 1].item()
        else:
            proba = self.model.predict_proba(X_scaled)
            prob = proba[0, 1] if proba.shape[1] > 1 else 0.5

        sig = ("STRONG BUY" if prob > 0.65 else "BUY" if prob > 0.55 else
               "STRONG SELL" if prob < 0.35 else "SELL" if prob < 0.45 else "HOLD")

        return {"prob_up": prob, "prob_down": 1 - prob,
                "signal": sig, "close": df.iloc[i]["close"],
                "datetime": str(df.iloc[i]["datetime"])}


# ================================================================
# 5. Meta-Learner 动态融合权重
# ================================================================
class MetaFusion:
    """
    元学习器：根据市场环境动态决定规则引擎 vs 神经网络的融合权重。

    输入特征: ATR(波动率), ADX(趋势强度), 量比, VWAP偏离
    输出: 神经网络权重 ∈ [0.1, 0.5]
    """
    def __init__(self):
        self.model = LogisticRegression(C=1.0, max_iter=1000)
        self.scaler = StandardScaler()
        self._fitted = False

    def _extract_regime(self, t0) -> np.ndarray:
        """从 T+0 数据提取市场体制特征。"""
        df = t0.df
        if df is None or len(df) < 30:
            return np.array([[0.5, 0.2, 1.0, 0.0]])

        latest = df.iloc[-20:]  # 最近 20 根 K 线

        # ATR 近似: 最近 20 根振幅均值
        atr = (latest["high"] - latest["low"]).mean() / latest["close"].mean()

        # 趋势强度: |close - ema12| / close
        if "ema12" in df.columns:
            trend_strength = abs(latest["close"].iloc[-1] - latest.get("ema12", latest["close"]).iloc[-1])
            trend_strength = trend_strength / latest["close"].iloc[-1]
        else:
            trend_strength = 0.01

        # 量比
        vol_ratio = latest.get("vol_ratio", pd.Series([1.0])).iloc[-1]
        if pd.isna(vol_ratio):
            vol_ratio = 1.0

        # VWAP 偏离
        vwap_bias = abs(latest.get("vwap_bias", pd.Series([0.0])).iloc[-1])
        if pd.isna(vwap_bias):
            vwap_bias = 0.0

        return np.array([[atr, trend_strength, vol_ratio, vwap_bias]])

    def train(self, t0, rule_score: float, nn_prob: float, actual_direction: int):
        """
        在线训练：记录规则得分、NN概率和实际结果。
        运行足够多轮后可以 fit LogisticRegression。
        这里用启发式方法设置初始权重。
        """
        pass  # 预留接口，当前用启发式规则

    def get_nn_weight(self, t0) -> float:
        """返回动态 NN 权重。"""
        regime = self._extract_regime(t0)[0]
        atr, trend, vol_r, vwap_b = regime

        # 启发式规则（可被训练后的 meta-model 替代）:
        # - 高波动 (ATR > 2%)  → 偏规则 (规则在高波动中更可靠)
        # - 强趋势             → 偏 NN (NN 在趋势行情中表现更好)
        # - 极端量能            → 偏规则
        # - VWAP 极端偏离       → 偏规则

        base_weight = 0.30

        if atr > 0.02:
            base_weight -= 0.08  # 高波动：少信 NN
        if trend > 0.015:
            base_weight += 0.05  # 强趋势：多信 NN
        if vol_r > 2.5 or vol_r < 0.4:
            base_weight -= 0.05  # 极端量能：少信 NN
        if vwap_b > 0.03:
            base_weight -= 0.05  # VWAP 极端：少信 NN

        return float(np.clip(base_weight, 0.10, 0.50))


# ================================================================
# 6. 主入口
# ================================================================
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        nm = T0NeuralModel()
        r = nm.train()
        print(f"Result: {r}")
    else:
        nm = T0NeuralModel()
        nm.load()
        code = sys.argv[1] if len(sys.argv) > 1 else "600105"
        from src.t0_predictor import T0Predictor
        t0 = T0Predictor(lookback_days=60)
        t0.load_data(code)
        r = nm.predict(t0)
        print(f"\n{code}: prob_up={r['prob_up']:.1%}, signal={r['signal']}")
