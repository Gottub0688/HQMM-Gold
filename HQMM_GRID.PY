# -*- coding: utf-8 -*-
"""
HQMM + GMM + MVTF - 修复版本 + 参数网格搜索

新增内容:
- Grid Search：在CONFIG里写候选参数列表，自动跑组合并输出最优结果
- 每个组合输出到 out_dir/grid_runs/run_xxx/
- 汇总输出 grid_search_results.csv（含指标、参数、路径）

运行: python hqmm_xau_fixed.py
"""

import os
import re
import glob
import json
import math
import time
import copy
import warnings
import itertools
from dataclasses import dataclass, asdict
from typing import Optional, Tuple, Dict, Any, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.mixture import GaussianMixture
import torch


# ============================================================================
# 配置区 - 所有参数在这里修改
# ============================================================================

@dataclass
class Config:
    """所有可配置参数"""

    # --- 数据路径 ---
    data_dir: str = r"C:\vscode\gold_quant_framework\gold_quant_framework\{data,models,strategies,utils,configs,notebooks,logs,checkpoints}"
    pattern: str = "DAT_MT_XAUUSD_M1_*.csv"
    csv: str = ""                         # 单文件路径（优先于data_dir）
    out_dir: str = "out_hqmm_xau_single1"

    # --- 数据处理 ---
    resample_tf: str = "1D"
    window: int = 120
    gmm_components: int = 5
    zscore_delta: bool = True

    # --- 训练/测试划分 ---
    train_ratio: float = 0.7

    # --- HQMM模型 ---
    obs_dim: int = 6
    rho_dim: int = 4
    epochs: int = 600
    lr: float = 0.02
    seed: int = 22842

    # --- 状态权重校准 ---
    horizon: int = 5
    weight_mode: str = "differential"   # calibrated/alternating/differential

    # --- 信号生成 ---
    use_dynamic_threshold: bool = True
    hyst_pos_quantile: float = 0.55
    hyst_neg_quantile: float = 0.45
    hyst_pos: float = 0.02
    hyst_neg: float = -0.02
    min_hold: int = 5

    # --- 平滑参数 ---
    prob_ema_span: int = 20
    score_ema_span: int = 10
    score_clip_q: float = 0.98
    score_scale: str = "tanh"           # none/zscore/tanh

    # --- 零均值化 ---
    zero_mean_score: bool = False
    rolling_normalize: bool = True
    rolling_window: int = 20

    # --- 信号反转 ---
    reverse_signal: bool = False

    # --- 趋势过滤 ---
    use_trend_filter: bool = True
    trend_ma_period: int = 120
    trend_mode: str = "filter"          # filter/bias/none

    # --- 回测 ---
    ic: float = 1_000_000.0

    # =======================================================================
    # Grid Search 设置（新增）
    # =======================================================================
    enable_grid_search: bool = False     # True: 跑网格搜索；False: 只跑单次
    grid_runs_subdir: str = "grid_runs" # out_dir 下的子目录
    grid_rank_by: str = "final_return"  # 选择最优组合的指标: final_return / sharpe / calmar
    grid_max_combos: int = 999999       # 限制最大组合数（防止组合爆炸）
    grid_early_skip_if_error: bool = True

    # 网格参数：key 必须是 Config 的字段名，value 是候选列表
    # 你可以把 epochs 放小一点做搜索，然后用最优参数再跑 epochs=600 做最终训练
    grid: Dict[str, List[Any]] = None


# 创建全局配置实例
CFG = Config()
if CFG.grid is None:
    # 默认给一个“合理的”网格（你可以按需扩）
    CFG.grid = {
        "window": [30, 60],
        "gmm_components": [5],
        "rho_dim": [4],
        "epochs": [600],
        "lr": [0.02],
        "horizon": [5],
        "prob_ema_span": [10, 20, 60],
        "score_ema_span": [10, 20, 60],
        "rolling_window": [10, 20, 30],
        "min_hold": [5],
        "trend_ma_period": [30, 60, 120],
        "reverse_signal": [True, False],
        "trend_mode": ["filter"],
        "hyst_pos_quantile": [0.55],
        "hyst_neg_quantile": [0.45],
    }


# ============================================================================
# 工具函数
# ============================================================================

def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def safe_float(x, default=np.nan):
    try:
        return float(x)
    except Exception:
        return default


# ============================================================================
# CSV读取（支持MT5无表头格式）
# ============================================================================

def _norm_col(c: str) -> str:
    c = str(c).strip()
    c = c.replace("<", "").replace(">", "")
    c = c.replace(" ", "").replace("\ufeff", "")
    return c.lower()

def _looks_like_date(s: str) -> bool:
    return bool(re.match(r"^\d{4}[./-]\d{2}[./-]\d{2}$", str(s)))

def _looks_like_time(s: str) -> bool:
    return bool(re.match(r"^\d{1,2}:\d{2}(:\d{2})?$", str(s)))

def read_ohlc_csv_any(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [_norm_col(c) for c in df.columns]

    rename_map = {
        "open": "open", "high": "high", "low": "low", "close": "close",
        "o": "open", "h": "high", "l": "low", "c": "close",
        "tickvol": "volume", "tick_volume": "volume", "volume": "volume", "vol": "volume",
        "date": "date", "time": "time", "timestamp": "dt", "datetime": "dt", "dt": "dt",
    }
    df = df.rename(columns={c: rename_map.get(c, c) for c in df.columns})

    has_ohlc = all(col in df.columns for col in ["open", "high", "low", "close"])

    if not has_ohlc:
        cols = list(df.columns)
        if len(cols) >= 6 and _looks_like_date(cols[0]) and _looks_like_time(cols[1]):
            raw = pd.read_csv(path, header=None)
            if raw.shape[1] < 6:
                raise ValueError(f"{os.path.basename(path)} headerless but <6 cols")
            if raw.shape[1] == 6:
                raw.columns = ["date", "time", "open", "high", "low", "close"]
                raw["volume"] = 0.0
            else:
                raw.columns = ["date", "time", "open", "high", "low", "close"] + \
                              [f"extra_{i}" for i in range(raw.shape[1] - 6)]
                raw["volume"] = raw["extra_0"]
            df = raw

    df.columns = [_norm_col(c) for c in df.columns]

    if "dt" in df.columns:
        df["dt"] = pd.to_datetime(df["dt"], errors="coerce")
    elif "date" in df.columns and "time" in df.columns:
        df["dt"] = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str), errors="coerce")
    elif "date" in df.columns:
        df["dt"] = pd.to_datetime(df["date"], errors="coerce")
    else:
        raise ValueError(f"Cannot find datetime in {os.path.basename(path)}")

    for c in ["open", "high", "low", "close"]:
        if c not in df.columns:
            raise ValueError(f"{os.path.basename(path)} missing {c}")

    if "volume" not in df.columns:
        df["volume"] = 0.0

    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["dt", "close"]).sort_values("dt").reset_index(drop=True)
    return df[["dt", "open", "high", "low", "close", "volume"]]


def load_and_concat_csvs(data_dir: str, pattern: str, max_files: int = 999) -> pd.DataFrame:
    paths = sorted(glob.glob(os.path.join(data_dir, pattern)))
    if not paths:
        raise FileNotFoundError(f"No files match: {os.path.join(data_dir, pattern)}")
    paths = paths[:max_files]
    print(f"[LOAD] Found {len(paths)} files.")

    dfs = []
    for p in paths:
        print(f"  Reading: {os.path.basename(p)}")
        dfs.append(read_ohlc_csv_any(p))

    all_df = pd.concat(dfs, axis=0, ignore_index=True)
    all_df = all_df.sort_values("dt").reset_index(drop=True)
    return all_df


# ============================================================================
# 数据重采样
# ============================================================================

def resample_ohlcv(df: pd.DataFrame, tf: str = "1D") -> pd.DataFrame:
    df = df.copy().set_index("dt").sort_index()
    o = df["open"].resample(tf).first()
    h = df["high"].resample(tf).max()
    l = df["low"].resample(tf).min()
    c = df["close"].resample(tf).last()
    v = df["volume"].resample(tf).sum()
    out = pd.DataFrame({
        "dt": o.index, "open": o.values, "high": h.values,
        "low": l.values, "close": c.values, "volume": v.values
    })
    out = out.dropna(subset=["close"]).reset_index(drop=True)
    return out


# ============================================================================
# GMM -> L序列（MVTF特征）
# ============================================================================

def compute_L_from_window(delta_window: np.ndarray, n_components: int,
                          seed: int, zscore: bool) -> float:
    x = delta_window.astype(np.float64)

    if zscore:
        std = x.std()
        if std < 1e-12:
            x = x - x.mean()
        else:
            x = (x - x.mean()) / std

    x = x.reshape(-1, 1)

    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        random_state=seed,
        reg_covar=1e-6,
        max_iter=300
    )
    gmm.fit(x)

    mus = gmm.means_.reshape(-1)
    covs = gmm.covariances_.reshape(-1)
    sigmas = np.sqrt(np.maximum(covs, 1e-12))

    idx = np.argsort(sigmas)
    mus_sorted = mus[idx]

    L = 0.0
    for i, mu in enumerate(mus_sorted, start=1):
        w = i * 0.05 + 0.05
        L += float(mu) * w
    return L


def build_L_series(close: np.ndarray, window: int, n_components: int,
                   seed: int, zscore_delta_in_window: bool) -> np.ndarray:
    delta = np.diff(close)
    Ls = []
    for i in range(window, len(delta) + 1):
        w = delta[i - window:i]
        Ls.append(compute_L_from_window(w, n_components, seed, zscore_delta_in_window))
    return np.array(Ls, dtype=np.float64)


# ============================================================================
# 量化离散化
# ============================================================================

def quantile_thresholds(train_L: np.ndarray, n_bins: int = 6) -> np.ndarray:
    qs = [(i + 1) / n_bins for i in range(n_bins - 1)]
    th = np.quantile(train_L, qs)
    th = np.unique(th)
    if len(th) < n_bins - 1:
        base = np.quantile(train_L, qs)
        eps = 1e-9
        th = base + eps * np.arange(len(base))
    return th


def L_to_state_quantile(L: np.ndarray, th: np.ndarray) -> np.ndarray:
    bins = np.digitize(L, th, right=True)
    return (bins + 1).astype(np.int64)


# ============================================================================
# HQMM模型（改进版，支持更大密度矩阵）
# ============================================================================

@dataclass
class HQMMConfig:
    obs_dim: int = 6
    rho_dim: int = 4
    epochs: int = 600
    lr: float = 2e-2
    device: str = "cpu"
    verbose_every: int = 50


def mat_inv_sqrt(M: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    Ms = 0.5 * (M + M.transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(Ms)
    evals = torch.clamp(evals, min=eps)
    inv_sqrt = (1.0 / torch.sqrt(evals)).diag_embed()
    return evecs @ inv_sqrt @ evecs.transpose(-1, -2)


def project_to_kraus(A: torch.Tensor) -> torch.Tensor:
    n_obs = A.shape[0]
    d = A.shape[1]
    M = torch.zeros((d, d), dtype=A.dtype, device=A.device)
    for s in range(n_obs):
        M = M + A[s].transpose(0, 1) @ A[s]
    Minv_sqrt = mat_inv_sqrt(M)
    K = torch.einsum("sij,jk->sik", A, Minv_sqrt)
    return K


def init_rho(d: int, device: torch.device, dtype=torch.float64) -> torch.Tensor:
    A = torch.randn((d, d), dtype=dtype, device=device) * 0.3
    rho = A @ A.T + torch.eye(d, dtype=dtype, device=device) * 0.1
    rho = 0.5 * (rho + rho.T)
    rho = rho / torch.trace(rho)
    return rho


def hqmm_loglikelihood(states: torch.Tensor, K: torch.Tensor,
                       rho0: torch.Tensor) -> torch.Tensor:
    rho = rho0
    ll = torch.zeros((), dtype=K.dtype, device=K.device)
    for s in states:
        idx = int(s.item()) - 1
        Ks = K[idx]
        num = Ks @ rho @ Ks.transpose(0, 1)
        p = torch.trace(num)
        p = torch.clamp(p, min=1e-12)
        ll = ll + torch.log(p)
        rho = num / p
        rho = 0.5 * (rho + rho.transpose(0, 1))
    return ll


def train_hqmm(train_states: np.ndarray, cfg: HQMMConfig, seed: int):
    set_seed(seed)
    device = torch.device(cfg.device)
    d = cfg.rho_dim

    rho0 = init_rho(d, device)
    rho0 = torch.nn.Parameter(rho0, requires_grad=False)

    A = torch.nn.Parameter(
        torch.randn((cfg.obs_dim, d, d), dtype=torch.float64, device=device) * 0.3 +
        torch.eye(d, dtype=torch.float64, device=device).unsqueeze(0) * 0.1
    )

    opt = torch.optim.Adam([A], lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.1)

    st = torch.tensor(train_states.astype(np.int64), device=device)
    hist = []

    print(f"[HQMM] Training with rho_dim={d}, obs_dim={cfg.obs_dim}, epochs={cfg.epochs}")

    for epoch in range(1, cfg.epochs + 1):
        opt.zero_grad()
        K = project_to_kraus(A)
        ll = hqmm_loglikelihood(st, K, rho0)
        loss = -ll / st.numel()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([A], max_norm=1.0)
        opt.step()
        scheduler.step()
        hist.append(float(loss.detach().cpu().item()))

        if cfg.verbose_every and (epoch == 1 or epoch % cfg.verbose_every == 0):
            print(f"  epoch {epoch:4d}/{cfg.epochs} | loss = {hist[-1]:.6f} | lr = {scheduler.get_last_lr()[0]:.6f}")

    with torch.no_grad():
        K_final = project_to_kraus(A).detach().cpu().numpy()
        rho0_np = rho0.detach().cpu().numpy()

    return K_final, rho0_np, hist


# ============================================================================
# HQMM过滤器
# ============================================================================

def obs_probs(rho: np.ndarray, K: np.ndarray) -> np.ndarray:
    ps = []
    for i in range(K.shape[0]):
        Ks = K[i]
        p = np.trace(Ks @ rho @ Ks.T)
        ps.append(max(float(p), 1e-12))
    ps = np.array(ps, dtype=np.float64)
    ps = ps / ps.sum()
    return ps


def update_rho(rho: np.ndarray, K: np.ndarray, obs_state: int) -> np.ndarray:
    Ks = K[obs_state - 1]
    num = Ks @ rho @ Ks.T
    p = max(float(np.trace(num)), 1e-12)
    rho_new = num / p
    rho_new = 0.5 * (rho_new + rho_new.T)
    rho_new = rho_new / np.trace(rho_new)
    return rho_new


# ============================================================================
# 平滑和校准
# ============================================================================

def ema_1d(x: np.ndarray, span: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if span <= 1 or len(x) == 0:
        return x.copy()
    alpha = 2.0 / (span + 1.0)
    y = np.empty_like(x, dtype=np.float64)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = alpha * x[i] + (1.0 - alpha) * y[i - 1]
    return y


def sma_1d(x: np.ndarray, period: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if period <= 1:
        return x.copy()
    y = np.full_like(x, np.nan)
    for i in range(period - 1, len(x)):
        y[i] = np.mean(x[i - period + 1:i + 1])
    return y


def compute_trend_signal(close: np.ndarray, ma_period: int) -> np.ndarray:
    ma = sma_1d(close, ma_period)
    trend = np.zeros(len(close), dtype=np.int64)
    for i in range(len(close)):
        if np.isnan(ma[i]):
            trend[i] = 0
        elif close[i] > ma[i]:
            trend[i] = 1
        else:
            trend[i] = -1
    return trend


def apply_trend_filter(pos: np.ndarray, trend: np.ndarray, mode: str) -> np.ndarray:
    new_pos = pos.copy()

    if mode == "filter":
        for i in range(len(pos)):
            if trend[i] == 1 and pos[i] == -1:
                new_pos[i] = 0
            elif trend[i] == -1 and pos[i] == 1:
                new_pos[i] = 0

    elif mode == "bias":
        for i in range(len(pos)):
            if trend[i] == 1 and pos[i] == -1:
                new_pos[i] = 1
            elif trend[i] == -1 and pos[i] == 1:
                new_pos[i] = -1

    return new_pos


def rolling_zscore(x: np.ndarray, window: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.zeros_like(x)

    for i in range(len(x)):
        start = max(0, i - window + 1)
        chunk = x[start:i + 1]
        if len(chunk) < 5:
            y[i] = 0.0
        else:
            mu = np.mean(chunk)
            std = np.std(chunk)
            if std < 1e-12:
                y[i] = 0.0
            else:
                y[i] = (x[i] - mu) / std
    return y


def robust_scale_weights(w: np.ndarray, clip_q: float = 0.98,
                         mode: str = "tanh") -> np.ndarray:
    w = np.asarray(w, dtype=np.float64).copy()
    q = min(max(clip_q, 0.50), 0.9999)
    lo = float(np.quantile(w, 1.0 - q))
    hi = float(np.quantile(w, q))
    if hi <= lo:
        lo, hi = float(w.min()), float(w.max())

    w = np.clip(w, lo, hi)

    if mode == "none":
        return w

    if mode == "zscore":
        mu = float(np.mean(w))
        sd = float(np.std(w) + 1e-12)
        z = (w - mu) / sd
        return np.tanh(z)

    scale = max(abs(lo), abs(hi), 1e-12)
    return np.tanh(w / scale)


def calibrate_state_weights(train_states: np.ndarray, train_close: np.ndarray,
                            horizon: int, obs_dim: int = 6) -> np.ndarray:
    h = int(horizon)
    if h < 1:
        raise ValueError("horizon must be >= 1")
    n = min(len(train_states), len(train_close))
    if n <= h + 5:
        raise ValueError("Train too short for horizon calibration.")

    fwd = (train_close[h:] / train_close[:-h]) - 1.0
    st = train_states[:len(fwd)]

    w = np.zeros(obs_dim, dtype=np.float64)
    cnt = np.zeros(obs_dim, dtype=np.int64)
    for k in range(1, obs_dim + 1):
        mask = (st == k)
        if mask.any():
            w[k - 1] = float(np.mean(fwd[mask]))
            cnt[k - 1] = int(mask.sum())
        else:
            w[k - 1] = 0.0
            cnt[k - 1] = 0

    print(f"[CALIB] horizon={h} | per-state counts: {cnt.tolist()}")
    print(f"[CALIB] raw w_state (mean fwd return): {[f'{x:.6f}' for x in w]}")
    return w


def score_from_probs(ps: np.ndarray, w_state: np.ndarray) -> float:
    return float(np.dot(ps, w_state))


# ============================================================================
# 信号生成
# ============================================================================

def signal_state_machine(scores: np.ndarray, hyst_pos: float,
                         hyst_neg: float, min_hold: int) -> np.ndarray:
    pos = np.zeros(len(scores), dtype=np.int64)
    cur = 0
    hold = 10**9

    for i, sc in enumerate(scores):
        allow_change = (hold >= min_hold)

        desired = cur
        if sc >= hyst_pos:
            desired = +1
        elif sc <= hyst_neg:
            desired = -1
        else:
            desired = cur

        if allow_change and desired != cur:
            cur = desired
            hold = 0
        else:
            hold += 1

        pos[i] = cur
    return pos


def compute_dynamic_thresholds(train_scores: np.ndarray,
                               pos_q: float, neg_q: float) -> Tuple[float, float]:
    hyst_pos = float(np.quantile(train_scores, pos_q))
    hyst_neg = float(np.quantile(train_scores, neg_q))
    return hyst_pos, hyst_neg


# ============================================================================
# 回测 + 指标（新增：用于网格搜索）
# ============================================================================

def backtest_close_to_close(close: np.ndarray, pos: np.ndarray,
                            ic: float) -> np.ndarray:
    equity = np.zeros(len(close), dtype=np.float64)
    equity[0] = ic
    for t in range(len(close) - 1):
        p = int(pos[t])
        if p == 0:
            equity[t + 1] = equity[t]
        elif p > 0:
            equity[t + 1] = equity[t] * (close[t + 1] / close[t])
        else:
            equity[t + 1] = equity[t] * (close[t] / close[t + 1])
    return equity


def max_drawdown(equity: np.ndarray) -> float:
    eq = np.asarray(equity, dtype=np.float64)
    peak = np.maximum.accumulate(eq)
    dd = (eq / np.maximum(peak, 1e-12)) - 1.0
    return float(dd.min())  # negative


def sharpe_ratio(equity: np.ndarray, eps: float = 1e-12) -> float:
    eq = np.asarray(equity, dtype=np.float64)
    if len(eq) < 3:
        return np.nan
    rets = eq[1:] / eq[:-1] - 1.0
    mu = np.mean(rets)
    sd = np.std(rets)
    if sd < eps:
        return np.nan
    return float(mu / sd * np.sqrt(252.0))  # 日频近似（你是1D resample）


def count_trades(pos: np.ndarray) -> int:
    p = np.asarray(pos, dtype=np.int64)
    if len(p) < 2:
        return 0
    return int(np.sum(p[1:] != p[:-1]))


# ============================================================================
# 绘图
# ============================================================================

def plot_pred_vs_obs_bands(dates, pred_pos, obs_pos, out_path: str):
    fig = plt.figure(figsize=(14, 3))
    ax = plt.gca()

    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.75])
    ax.set_yticklabels(["OBS", "PRED"])
    ax.set_xlabel("Date")
    ax.set_title("Regime Bands: PRED (top) vs OBS (bottom)")

    n = min(len(pred_pos), len(dates) - 1, len(obs_pos))
    for t in range(n):
        p = int(pred_pos[t])
        if p != 0:
            color = "green" if p > 0 else "red"
            ax.axvspan(dates[t], dates[t+1], ymin=0.55, ymax=0.95, alpha=0.25, color=color)
        o = int(obs_pos[t])
        if o != 0:
            color = "green" if o > 0 else "red"
            ax.axvspan(dates[t], dates[t+1], ymin=0.05, ymax=0.45, alpha=0.25, color=color)

    ax.set_xlim(dates[0], dates[-1])
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_state_weight_bar(w_raw: np.ndarray, w_scaled: np.ndarray,
                          out_path: str, horizon: int):
    fig = plt.figure(figsize=(10, 4))
    x = np.arange(1, len(w_raw) + 1)
    plt.bar(x - 0.15, w_raw, width=0.3, label="raw mean fwd ret", color="steelblue")
    plt.bar(x + 0.15, w_scaled, width=0.3, label="scaled weight", color="darkorange")
    plt.axhline(0, color='black', linewidth=0.5)
    plt.xticks(x, [f"S{i}" for i in x])
    plt.title(f"State Calibration Weights (horizon={horizon})")
    plt.xlabel("State")
    plt.ylabel("Weight")
    plt.legend(loc="best")
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_prob_distribution_over_time(dates, prob_history: np.ndarray, out_path: str):
    fig, ax = plt.subplots(figsize=(14, 5))
    n_states = prob_history.shape[1]
    ax.stackplot(dates[:len(prob_history)], prob_history.T,
                 labels=[f"S{i+1}" for i in range(n_states)],
                 alpha=0.7)
    ax.set_title("HQMM State Probability Distribution Over Time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Probability")
    ax.legend(loc="upper left", ncol=min(n_states, 6))
    ax.set_ylim(0, 1)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_score_distribution(train_scores: np.ndarray, test_scores: np.ndarray,
                            hyst_pos: float, hyst_neg: float, out_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(train_scores, bins=50, alpha=0.7, color="steelblue", edgecolor="white")
    axes[0].axvline(hyst_pos, color="green", linestyle="--", label=f"hyst_pos={hyst_pos:.4f}")
    axes[0].axvline(hyst_neg, color="red", linestyle="--", label=f"hyst_neg={hyst_neg:.4f}")
    axes[0].axvline(0, color="black", linestyle="-", linewidth=0.5)
    axes[0].set_title("Train Score Distribution")
    axes[0].set_xlabel("Score")
    axes[0].legend()

    axes[1].hist(test_scores, bins=50, alpha=0.7, color="darkorange", edgecolor="white")
    axes[1].axvline(hyst_pos, color="green", linestyle="--", label=f"hyst_pos={hyst_pos:.4f}")
    axes[1].axvline(hyst_neg, color="red", linestyle="--", label=f"hyst_neg={hyst_neg:.4f}")
    axes[1].axvline(0, color="black", linestyle="-", linewidth=0.5)
    axes[1].set_title("Test Score Distribution")
    axes[1].set_xlabel("Score")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# ============================================================================
# 核心：跑一次策略（新增：网格搜索会反复调用）
# ============================================================================

def run_once(cfg: Config, run_out_dir: str, base_df_cache: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """
    跑一次完整流程，输出文件到 run_out_dir。
    返回 dict：指标 + 路径 + 关键中间量（用于grid汇总）。
    """
    t0 = time.time()
    ensure_dir(run_out_dir)
    set_seed(cfg.seed)
    warnings.filterwarnings("ignore")

    # 1) 加载数据（可缓存）
    if base_df_cache is not None:
        df = base_df_cache
    else:
        if cfg.csv:
            print(f"\n[LOAD] Single file: {cfg.csv}")
            df = read_ohlc_csv_any(cfg.csv)
        else:
            if not cfg.data_dir:
                raise ValueError("Provide either csv or data_dir in Config.")
            df = load_and_concat_csvs(cfg.data_dir, cfg.pattern)

    # 2) 重采样
    bars = resample_ohlcv(df, tf=cfg.resample_tf)
    bars = bars.dropna(subset=["close"]).reset_index(drop=True)

    if len(bars) < cfg.window + 200:
        raise ValueError(f"Not enough bars ({len(bars)}). Reduce window or add more data.")

    dates = bars["dt"].values
    close = bars["close"].astype(np.float64).values

    # 3) L 序列
    Ls = build_L_series(
        close=close,
        window=cfg.window,
        n_components=cfg.gmm_components,
        seed=cfg.seed,
        zscore_delta_in_window=cfg.zscore_delta
    )
    aligned_dates = dates[cfg.window:]
    aligned_close = close[cfg.window:]

    # 4) 切分
    T = len(Ls)
    train_T = int(T * cfg.train_ratio)
    if train_T < 200:
        raise ValueError("Train too small. Increase train_ratio or use more data.")

    train_L = Ls[:train_T]
    test_L = Ls[train_T:]

    # 5) 离散化
    th = quantile_thresholds(train_L, n_bins=cfg.obs_dim)
    states = L_to_state_quantile(Ls, th)
    train_states = states[:train_T]
    test_states = states[train_T:]

    train_dates = aligned_dates[:train_T]
    test_dates = aligned_dates[train_T:]
    train_close = aligned_close[:train_T]
    test_close = aligned_close[train_T:]

    # 6) 校准权重
    if cfg.weight_mode == "alternating":
        w_raw = np.array([1.0 if (i % 2 == 0) else -1.0 for i in range(cfg.obs_dim)], dtype=np.float64)
        w_state = w_raw.copy()
    elif cfg.weight_mode == "differential":
        w_raw = calibrate_state_weights(train_states, train_close, horizon=cfg.horizon, obs_dim=cfg.obs_dim)
        w_centered = w_raw - np.mean(w_raw)
        max_abs = np.max(np.abs(w_centered)) + 1e-12
        w_state = w_centered / max_abs
    else:
        w_raw = calibrate_state_weights(train_states, train_close, horizon=cfg.horizon, obs_dim=cfg.obs_dim)
        w_state = robust_scale_weights(w_raw, clip_q=cfg.score_clip_q, mode=cfg.score_scale)

    pW = os.path.join(run_out_dir, "state_weight_calibration.png")
    plot_state_weight_bar(w_raw, w_state, pW, horizon=cfg.horizon)

    # 7) 训练 HQMM
    hqmm_cfg = HQMMConfig(
        obs_dim=cfg.obs_dim,
        rho_dim=cfg.rho_dim,
        epochs=cfg.epochs,
        lr=cfg.lr,
        verbose_every=max(1, cfg.epochs // 10)
    )
    K, rho0, loss_hist = train_hqmm(train_states, hqmm_cfg, seed=cfg.seed)

    # 8) 训练集分数分布（用于动态阈值）
    rho_train = rho0.copy()
    train_scores_raw = []
    train_prob_history = []

    prob_span = max(int(cfg.prob_ema_span), 1)
    alpha_p = 2.0 / (prob_span + 1.0)
    ps_ema = None

    for s in train_states[:-1]:
        ps = obs_probs(rho_train, K)
        train_prob_history.append(ps.copy())

        if ps_ema is None:
            ps_ema = ps.copy()
        else:
            ps_ema = alpha_p * ps + (1.0 - alpha_p) * ps_ema

        sc = score_from_probs(ps_ema, w_state)
        train_scores_raw.append(sc)
        rho_train = update_rho(rho_train, K, int(s))

    train_scores_raw = np.array(train_scores_raw, dtype=np.float64)
    train_scores = ema_1d(train_scores_raw, span=cfg.score_ema_span)

    if cfg.rolling_normalize:
        train_scores_normalized = rolling_zscore(train_scores, window=cfg.rolling_window)
    else:
        train_scores_normalized = train_scores

    # 9) 阈值
    if cfg.use_dynamic_threshold:
        if cfg.rolling_normalize:
            hyst_pos, hyst_neg = 0.3, -0.3
        else:
            hyst_pos, hyst_neg = compute_dynamic_thresholds(
                train_scores_normalized, cfg.hyst_pos_quantile, cfg.hyst_neg_quantile
            )
    else:
        hyst_pos, hyst_neg = cfg.hyst_pos, cfg.hyst_neg

    rho_at_split = rho_train.copy()

    # 10) 测试预测
    n_steps = min(len(test_states) - 1, len(test_close) - 1)
    score_raw = np.zeros(n_steps, dtype=np.float64)
    score = np.zeros(n_steps, dtype=np.float64)
    pred_states = np.zeros(n_steps, dtype=np.int64)
    obs_pos = np.zeros(n_steps, dtype=np.int64)
    test_prob_history = []

    rho = rho_at_split.copy()
    ps_ema = None
    obs_sign_map = np.where(w_state >= 0, 1, -1).astype(np.int64)

    for t in range(n_steps):
        ps = obs_probs(rho, K)
        test_prob_history.append(ps.copy())

        if ps_ema is None:
            ps_ema = ps.copy()
        else:
            ps_ema = alpha_p * ps + (1.0 - alpha_p) * ps_ema

        sc = score_from_probs(ps_ema, w_state)
        score_raw[t] = sc
        score[t] = sc
        pred_states[t] = int(np.argmax(ps_ema)) + 1

        s_obs = int(test_states[t])
        obs_pos[t] = int(obs_sign_map[s_obs - 1])
        rho = update_rho(rho, K, s_obs)

    test_prob_history = np.array(test_prob_history, dtype=np.float64)
    score = ema_1d(score, span=cfg.score_ema_span)

    if cfg.rolling_normalize:
        score = rolling_zscore(score, window=cfg.rolling_window)

    if cfg.zero_mean_score:
        score_mu = float(np.mean(train_scores))
        score = score - score_mu
    else:
        score_mu = 0.0

    pred_pos = signal_state_machine(score, hyst_pos, hyst_neg, cfg.min_hold)

    if cfg.reverse_signal:
        pred_pos = -pred_pos

    if cfg.use_trend_filter and cfg.trend_mode != "none":
        trend = compute_trend_signal(test_close[:n_steps], cfg.trend_ma_period)
        pred_pos = apply_trend_filter(pred_pos, trend, cfg.trend_mode)

    # 11) 回测
    equity = backtest_close_to_close(test_close[:n_steps + 1], pred_pos, ic=cfg.ic)
    price_norm = test_close[:n_steps + 1] / test_close[:n_steps + 1][0]
    equity_norm = equity / equity[0]

    final_return = (equity[-1] / equity[0] - 1.0) * 100.0
    buy_hold_return = (test_close[n_steps] / test_close[0] - 1.0) * 100.0
    mdd = max_drawdown(equity) * 100.0
    shrp = sharpe_ratio(equity)
    trades = count_trades(pred_pos)
    calmar = np.nan
    if not np.isnan(mdd) and mdd < 0:
        calmar = final_return / abs(mdd)

    # 12) 保存CSV
    out = pd.DataFrame({
        "date": test_dates[:n_steps + 1],
        "close": test_close[:n_steps + 1],
        "price_norm": price_norm,
        "equity": equity,
        "equity_norm": equity_norm,
    })
    out.loc[:n_steps - 1, "L"] = test_L[:n_steps]
    out.loc[:n_steps - 1, "obs_state"] = test_states[:n_steps]
    out.loc[:n_steps - 1, "pred_state"] = pred_states
    out.loc[:n_steps - 1, "score_raw"] = score_raw
    out.loc[:n_steps - 1, "regime_score"] = score
    out.loc[:n_steps - 1, "pos"] = pred_pos
    out.loc[:n_steps - 1, "obs_pos"] = obs_pos
    out.loc[:n_steps - 1, "hyst_pos"] = hyst_pos
    out.loc[:n_steps - 1, "hyst_neg"] = hyst_neg

    for k in range(cfg.obs_dim):
        out[f"w_state_raw_{k+1}"] = w_raw[k]
        out[f"w_state_{k+1}"] = w_state[k]

    out_csv = os.path.join(run_out_dir, "backtest_results.csv")
    out.to_csv(out_csv, index=False)

    # 13) 绘图
    p1 = os.path.join(run_out_dir, "price_trend.png")
    fig1 = plt.figure(figsize=(14, 5))
    plt.plot(dates, close)
    plt.title(f"Asset Close Trend ({cfg.resample_tf})")
    plt.xlabel("Date")
    plt.ylabel("Close")
    plt.tight_layout()
    fig1.savefig(p1, dpi=160)
    plt.close(fig1)

    p2 = os.path.join(run_out_dir, "overlay_price_vs_equity.png")
    fig2 = plt.figure(figsize=(14, 5))
    plt.plot(test_dates[:n_steps + 1], price_norm, label="Normalized Price", linewidth=1)
    plt.plot(test_dates[:n_steps + 1], equity_norm, label="HQMM Equity", linewidth=1.5)
    plt.title("Overlay: Normalized Price vs HQMM Equity")
    plt.xlabel("Date")
    plt.ylabel("Normalized Value")
    plt.legend(loc="best")
    plt.tight_layout()
    fig2.savefig(p2, dpi=160)
    plt.close(fig2)

    p3 = os.path.join(run_out_dir, "overlay_price_vs_regime_score.png")
    fig3 = plt.figure(figsize=(14, 5))
    ax1 = plt.gca()
    ax1.plot(test_dates[:n_steps + 1], price_norm, label="Normalized Price", linewidth=1)
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Normalized Price")
    ax2 = ax1.twinx()
    ax2.plot(test_dates[:n_steps], score, label="Regime Score", linestyle="--", color="orange")
    ax2.axhline(hyst_pos, color="green", linestyle=":", alpha=0.7, label=f"hyst_pos={hyst_pos:.4f}")
    ax2.axhline(hyst_neg, color="red", linestyle=":", alpha=0.7, label=f"hyst_neg={hyst_neg:.4f}")
    ax2.set_ylabel("Regime Score")
    plt.title("Overlay: Normalized Price vs Regime Score with Thresholds")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left")
    plt.tight_layout()
    fig3.savefig(p3, dpi=160)
    plt.close(fig3)

    p4 = os.path.join(run_out_dir, "price_with_pred_position_bands.png")
    fig_p4 = plt.figure(figsize=(14, 6))
    ax_p4 = plt.gca()
    ax_p4.plot(test_dates[:n_steps + 1], test_close[:n_steps + 1], label="Close", linewidth=1)

    if cfg.use_trend_filter:
        ma = sma_1d(test_close[:n_steps + 1], cfg.trend_ma_period)
        ax_p4.plot(test_dates[:n_steps + 1], ma, label=f"MA{cfg.trend_ma_period}",
                   linewidth=1.5, linestyle="--", color="purple", alpha=0.7)

    for t in range(n_steps):
        p = int(pred_pos[t])
        if p == 0:
            continue
        color = "green" if p > 0 else "red"
        ax_p4.axvspan(test_dates[t], test_dates[t + 1], alpha=0.15, color=color)

    ax_p4.set_title("Price with HQMM Position Bands (Green=Long, Red=Short)")
    ax_p4.set_xlabel("Date")
    ax_p4.set_ylabel("Close")
    ax_p4.legend(loc="best")
    plt.tight_layout()
    fig_p4.savefig(p4, dpi=160)
    plt.close(fig_p4)

    p5 = os.path.join(run_out_dir, "pred_vs_obs_bands.png")
    plot_pred_vs_obs_bands(test_dates[:n_steps + 1], pred_pos, obs_pos, p5)

    p6 = os.path.join(run_out_dir, "prob_distribution_over_time.png")
    plot_prob_distribution_over_time(test_dates[:n_steps], test_prob_history, p6)

    p7 = os.path.join(run_out_dir, "score_distribution.png")
    train_scores_for_plot = train_scores_normalized if cfg.rolling_normalize else train_scores
    plot_score_distribution(train_scores_for_plot, score, hyst_pos, hyst_neg, p7)

    p8 = os.path.join(run_out_dir, "training_loss.png")
    fig8 = plt.figure(figsize=(10, 4))
    plt.plot(loss_hist)
    plt.title("HQMM Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Negative Log-Likelihood")
    plt.tight_layout()
    fig8.savefig(p8, dpi=160)
    plt.close(fig8)

    # 保存本次run配置
    cfg_path = os.path.join(run_out_dir, "run_config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    # 汇总
    elapsed = time.time() - t0
    result = {
        "run_out_dir": run_out_dir,
        "out_csv": out_csv,
        "final_return": safe_float(final_return),
        "buy_hold_return": safe_float(buy_hold_return),
        "max_drawdown_pct": safe_float(mdd),
        "sharpe": safe_float(shrp),
        "calmar": safe_float(calmar),
        "trades": int(trades),
        "hyst_pos": float(hyst_pos),
        "hyst_neg": float(hyst_neg),
        "score_mu_subtracted": float(score_mu),
        "elapsed_sec": float(elapsed),
    }
    return result


# ============================================================================
# Grid Search（新增）
# ============================================================================

def make_grid_combos(grid: Dict[str, List[Any]], max_combos: int) -> List[Dict[str, Any]]:
    keys = list(grid.keys())
    vals = [grid[k] for k in keys]
    combos = []
    for tup in itertools.product(*vals):
        d = {k: v for k, v in zip(keys, tup)}
        combos.append(d)
        if len(combos) >= max_combos:
            break
    return combos


def score_for_ranking(row: Dict[str, Any], metric: str) -> float:
    if metric == "final_return":
        return safe_float(row.get("final_return"), -1e18)
    if metric == "sharpe":
        return safe_float(row.get("sharpe"), -1e18)
    if metric == "calmar":
        return safe_float(row.get("calmar"), -1e18)
    return safe_float(row.get("final_return"), -1e18)


def grid_search(cfg: Config):
    ensure_dir(cfg.out_dir)
    grid_root = os.path.join(cfg.out_dir, cfg.grid_runs_subdir)
    ensure_dir(grid_root)

    # 先加载一次数据，避免每个组合重复IO
    print("\n[GRID] Loading data once for caching...")
    if cfg.csv:
        base_df = read_ohlc_csv_any(cfg.csv)
    else:
        base_df = load_and_concat_csvs(cfg.data_dir, cfg.pattern)

    combos = make_grid_combos(cfg.grid, cfg.grid_max_combos)
    print(f"\n[GRID] Total combos to run: {len(combos)} (cap={cfg.grid_max_combos})")
    print(f"[GRID] Rank by: {cfg.grid_rank_by}")

    results = []
    best = None
    best_score = -1e30

    for idx, combo in enumerate(combos, start=1):
        run_cfg = copy.deepcopy(cfg)
        # 覆盖参数
        for k, v in combo.items():
            if not hasattr(run_cfg, k):
                raise ValueError(f"Grid param '{k}' is not a Config field.")
            setattr(run_cfg, k, v)

        # 让每个组合的seed略微不同（避免完全相同初始化）
        run_cfg.seed = int(cfg.seed + idx * 100)

        run_name = f"run_{idx:04d}"
        run_dir = os.path.join(grid_root, run_name)

        print("\n" + "=" * 80)
        print(f"[GRID] {idx}/{len(combos)} | {run_name}")
        print(f"[GRID] Params: {combo}")
        print("=" * 80)

        try:
            r = run_once(run_cfg, run_dir, base_df_cache=base_df)

            # 记录参数到结果行里
            row = {}
            row.update(combo)
            row.update(r)

            rank_val = score_for_ranking(row, cfg.grid_rank_by)
            row["rank_metric"] = cfg.grid_rank_by
            row["rank_value"] = rank_val

            results.append(row)

            if rank_val > best_score:
                best_score = rank_val
                best = row
                print(f"[GRID] ✅ New best ({cfg.grid_rank_by}={best_score:.6f}) -> {run_name}")

        except Exception as e:
            print(f"[GRID] ❌ Error in {run_name}: {repr(e)}")
            if not cfg.grid_early_skip_if_error:
                raise
            # 仍然记录一条失败日志
            fail_row = {}
            fail_row.update(combo)
            fail_row.update({
                "run_out_dir": run_dir,
                "error": repr(e),
            })
            results.append(fail_row)
            continue

    # 保存汇总
    df_res = pd.DataFrame(results)
    out_sum = os.path.join(cfg.out_dir, "grid_search_results.csv")
    df_res.to_csv(out_sum, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 80)
    print("[GRID] ✅ Grid Search Done")
    print(f"[GRID] Summary saved: {out_sum}")
    if best is not None:
        print(f"[GRID] Best by {cfg.grid_rank_by}: {best_score:.6f}")
        print(f"[GRID] Best run dir: {best.get('run_out_dir')}")
        print(f"[GRID] Best params: " +
              ", ".join([f"{k}={best[k]}" for k in cfg.grid.keys() if k in best]))
        print(f"[GRID] Best final_return={best.get('final_return'):.3f}% | sharpe={best.get('sharpe')} | mdd={best.get('max_drawdown_pct')}%")
    print("=" * 80)


# ============================================================================
# 主函数
# ============================================================================

def main():
    cfg = CFG
    ensure_dir(cfg.out_dir)
    warnings.filterwarnings("ignore")

    print("=" * 60)
    print("HQMM Trading Strategy - Fixed Version + Grid Search")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  rho_dim={cfg.rho_dim}, obs_dim={cfg.obs_dim}")
    print(f"  epochs={cfg.epochs}, lr={cfg.lr}")
    print(f"  enable_grid_search={cfg.enable_grid_search}")
    print("=" * 60)

    if cfg.enable_grid_search:
        grid_search(cfg)
    else:
        # 单次运行（输出仍在 out_dir 根目录下）
        single_dir = os.path.join(cfg.out_dir, "single_run")
        ensure_dir(single_dir)
        r = run_once(cfg, single_dir, base_df_cache=None)
        print("\n" + "=" * 60)
        print("✅ Done (single run)")
        print(f"Output dir: {single_dir}")
        print(f"Return: {r.get('final_return'):.2f}% | Sharpe: {r.get('sharpe')} | MDD%: {r.get('max_drawdown_pct')}")
        print("=" * 60)


if __name__ == "__main__":
    main()
