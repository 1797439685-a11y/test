#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
锂电池二维温度场重构：PINN 版本，替换 POD + Gappy POD 为物理信息神经网络。

对应流程：
1) 读取电学与 6 节点温度数据
2) 生成 2D 物理空间网格
3) 基于 Bernardi 方程计算发热量 Q
4) DE 算法辨识三阶 RC 热网络参数
5) 在线自适应状态观测器 + NDOB + RBF
6) PINN 数据准备（替换 POD 模态提取）
7) PINN 训练 + 全场预测（替换 Gappy POD 重构）
8) 6 点验证、指标打印与图像输出

依赖：
    pip install numpy pandas scipy torch matplotlib

默认读取当前目录下：
    cycle_record.csv
    cycle_temp_6nodes.csv
"""

from __future__ import annotations

import argparse
import warnings
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

try:
    from scipy.interpolate import PchipInterpolator
except Exception as exc:
    raise ImportError("需要安装 scipy：pip install scipy") from exc


DTYPE = torch.float64


def read_csv_auto(path: str | Path) -> pd.DataFrame:
    """按常见编码自动读取 CSV，保留原始列名。"""
    path = Path(path)
    last_exc: Optional[Exception] = None
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(f"无法读取 CSV：{path}") from last_exc


def to_1d_numpy(series: pd.Series) -> np.ndarray:
    """转成 MATLAB double 风格的一维 float64 数组。"""
    return series.to_numpy(dtype=np.float64).reshape(-1)


def pchip_eval(x: np.ndarray, y: np.ndarray, xq: np.ndarray, extrapolate: bool = True) -> np.ndarray:
    """MATLAB interp1/griddedInterpolant 的 pchip 对应实现。"""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    xq = np.asarray(xq, dtype=np.float64)

    if x[0] > x[-1]:
        x = x[::-1]
        y = y[::-1]

    interpolator = PchipInterpolator(x, y, extrapolate=extrapolate)
    return np.asarray(interpolator(xq), dtype=np.float64)


def matlab_movmean_centered(x: torch.Tensor, window: int) -> torch.Tensor:
    """复刻 MATLAB smoothdata(x, 'movmean', window) 的核心移动平均行为。"""
    if window <= 1:
        return x.clone()

    n = x.numel()
    kb = window // 2
    kf = window - kb - 1
    out = torch.empty_like(x)

    for i in range(n):
        lo = max(0, i - kb)
        hi = min(n, i + kf + 1)
        out[i] = torch.mean(x[lo:hi])

    return out


@torch.no_grad()
def cost_function_RC3(
    P: torch.Tensor, Cs1: float, Cs2: float, Q: torch.Tensor,
    dT1_target: torch.Tensor, dT2_target: torch.Tensor, t: torch.Tensor, dt: float,
) -> torch.Tensor:
    return batch_cost_function_RC3(P.reshape(1, 6), Cs1, Cs2, Q, dT1_target, dT2_target, t, dt)[0]


@torch.no_grad()
def batch_cost_function_RC3(
    P_batch: torch.Tensor, Cs1: float, Cs2: float, Q: torch.Tensor,
    dT1_target: torch.Tensor, dT2_target: torch.Tensor, t: torch.Tensor, dt: float,
) -> torch.Tensor:
    if P_batch.ndim == 1:
        P_batch = P_batch.reshape(1, 6)

    M = P_batch.shape[0]
    N = Q.numel()
    device = Q.device

    dT_in = torch.zeros(M, dtype=DTYPE, device=device)
    dT1_sim = torch.zeros(M, dtype=DTYPE, device=device)
    dT2_sim = torch.zeros(M, dtype=DTYPE, device=device)

    dT_in[:] = dT2_target[2]
    dT1_sim[:] = dT1_target[2]
    dT2_sim[:] = dT2_target[2]

    cost = (
        torch.sum((dT1_target[:3].reshape(1, 3).expand(M, 3) - dT1_target[:3].reshape(1, 3).expand(M, 3)) ** 2, dim=1)
        + torch.sum((dT2_target[:3].reshape(1, 3).expand(M, 3) - dT2_target[:3].reshape(1, 3).expand(M, 3)) ** 2, dim=1)
    )

    Ci = P_batch[:, 0]
    Ri1 = P_batch[:, 1]
    Ri2 = P_batch[:, 2]
    Ro1 = P_batch[:, 3]
    Ro2 = P_batch[:, 4]
    Rs = P_batch[:, 5]

    for k in range(3, N):
        gap = bool(
            (t[k] - t[k - 1] > 10)
            or (t[k - 1] - t[k - 2] > 10)
            or (t[k - 2] - t[k - 3] > 10)
        )
        if gap:
            dT_in[:] = dT2_target[k]
            dT1_sim[:] = dT1_target[k]
            dT2_sim[:] = dT2_target[k]
        else:
            prev_in = dT_in
            prev_t1 = dT1_sim
            prev_t2 = dT2_sim

            dT_in = prev_in + dt * (
                Q[k - 1] / Ci
                - (prev_in - prev_t1) / (Ci * Ri1)
                - (prev_in - prev_t2) / (Ci * Ri2)
            )
            dT1_sim = prev_t1 + dt * (
                (prev_in - prev_t1) / (Cs1 * Ri1)
                - prev_t1 / (Cs1 * Ro1)
                - (prev_t1 - prev_t2) / (Cs1 * Rs)
            )
            dT2_sim = prev_t2 + dt * (
                (prev_in - prev_t2) / (Cs2 * Ri2)
                - prev_t2 / (Cs2 * Ro2)
                + (prev_t1 - prev_t2) / (Cs2 * Rs)
            )

        cost = cost + (dT1_sim - dT1_target[k]) ** 2 + (dT2_sim - dT2_target[k]) ** 2

        bad_now = ~(torch.isfinite(dT_in) & torch.isfinite(dT1_sim) & torch.isfinite(dT2_sim))
        if bool(torch.any(bad_now)):
            cost[bad_now] = 1e12
            dT_in[bad_now] = dT2_target[k]
            dT1_sim[bad_now] = dT1_target[k]
            dT2_sim[bad_now] = dT2_target[k]

    cost = torch.where(torch.isfinite(cost), cost, torch.full_like(cost, 1e12))
    return cost


@torch.no_grad()
def differential_evolution_identification(
    Cs1: float, Cs2: float, Q_input: torch.Tensor,
    dT1_input: torch.Tensor, dT2_target: torch.Tensor,
    t: torch.Tensor, dt: float,
    seed: Optional[int] = None, population_size: int = 80,
    max_iter: int = 100, F_de: float = 0.8, CR: float = 0.9,
    progress_every: int = 10,
) -> Tuple[torch.Tensor, float]:
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    device = Q_input.device
    Dim = 6
    NP = int(population_size)
    MaxIt = int(max_iter)

    LB = torch.tensor([100.0, 0.001, 0.001, 1.0, 1.0, 1.0], dtype=DTYPE, device=device)
    UB = torch.tensor([5000.0, 30.0, 30.0, 300.0, 300.0, 300.0], dtype=DTYPE, device=device)

    Population = LB + torch.rand((NP, Dim), dtype=DTYPE, device=device) * (UB - LB)
    Fitness = batch_cost_function_RC3(Population, Cs1, Cs2, Q_input, dT1_input, dT2_target, t, dt)

    BestFitness, bestIdx = torch.min(Fitness, dim=0)
    BestTheta = Population[int(bestIdx.item()), :].clone()

    start_time = time.perf_counter()
    arange_np = np.arange(NP)

    for it in range(1, MaxIt + 1):
        idx_mat = np.empty((NP, 3), dtype=np.int64)
        for i in range(NP):
            pool = np.delete(arange_np, i)
            idx_mat[i] = np.random.choice(pool, size=3, replace=False)
        idxs = torch.as_tensor(idx_mat, dtype=torch.long, device=device)

        Mutant = Population[idxs[:, 0], :] + F_de * (Population[idxs[:, 1], :] - Population[idxs[:, 2], :])
        Mutant = torch.maximum(torch.minimum(Mutant, UB), LB)

        cross_mask = torch.rand((NP, Dim), dtype=DTYPE, device=device) < CR
        j_rand = torch.randint(0, Dim, (NP,), device=device)
        cross_mask[torch.arange(NP, device=device), j_rand] = True
        Trial = torch.where(cross_mask, Mutant, Population)

        TrialFitness = batch_cost_function_RC3(Trial, Cs1, Cs2, Q_input, dT1_input, dT2_target, t, dt)
        improved = TrialFitness < Fitness
        Population[improved, :] = Trial[improved, :]
        Fitness[improved] = TrialFitness[improved]

        curBestFitness, curBestIdx = torch.min(Fitness, dim=0)
        if curBestFitness < BestFitness:
            BestFitness = curBestFitness.clone()
            BestTheta = Population[int(curBestIdx.item()), :].clone()

        if progress_every > 0 and (it == 1 or it % progress_every == 0 or it == MaxIt):
            elapsed = time.perf_counter() - start_time
            print(f"  DE iter {it:3d}/{MaxIt}: BestCost = {BestFitness.item():.6f} | elapsed {elapsed:.1f}s")

    return BestTheta, float(BestFitness.item())


# =============================================================
# PINN: Physics-Informed Neural Network for 2D Temperature Field
# =============================================================

class PINN(nn.Module):
    """MLP mapping (x, y, t, Q) -> T with Swish activation."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        inputs = torch.stack([x, y, t, q], dim=1)
        return self.net(inputs).squeeze(-1)


def pinn_physics_loss(
    model: PINN,
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    q: torch.Tensor,
    alpha: float,
    rho_cp: float,
) -> torch.Tensor:
    """
    Compute 2D heat equation residual:
    residual = dT/dt - alpha * (d2T/dx2 + d2T/dy2) - Q/(rho_cp)
    Returns MSE of residual.
    """
    x_var = x.clone().detach().requires_grad_(True)
    y_var = y.clone().detach().requires_grad_(True)
    t_var = t.clone().detach().requires_grad_(True)
    q_val = q.clone().detach()

    T_pred = model(x_var, y_var, t_var, q_val)

    ones = torch.ones_like(T_pred)

    dT_dt = torch.autograd.grad(T_pred, t_var, ones, create_graph=True)[0]
    dT_dx = torch.autograd.grad(T_pred, x_var, ones, create_graph=True)[0]
    dT_dy = torch.autograd.grad(T_pred, y_var, ones, create_graph=True)[0]

    d2T_dx2 = torch.autograd.grad(dT_dx, x_var, ones, create_graph=True)[0]
    d2T_dy2 = torch.autograd.grad(dT_dy, y_var, ones, create_graph=True)[0]

    residual = dT_dt - alpha * (d2T_dx2 + d2T_dy2) - q_val / rho_cp
    return torch.mean(residual ** 2)


@torch.no_grad()
def run(args: argparse.Namespace) -> None:
    warnings.filterwarnings("ignore")
    torch.set_default_dtype(DTYPE)

    device = torch.device(args.device)

    # =============================================================
    # 1. 读取数据
    # =============================================================
    print("1. 加载电学与温度数据...")
    data_elec = read_csv_auto(args.record)
    data_temp = read_csv_auto(args.temp)

    if len(data_elec) != len(data_temp):
        raise ValueError(
            f"cycle_record 与 cycle_temp_6nodes 行数不一致：{len(data_elec)} vs {len(data_temp)}。"
        )

    N = len(data_elec)
    dt = 1.0

    t_np = to_1d_numpy(data_elec["测试时间(s)"])
    I_raw_np = to_1d_numpy(data_elec["电流(A)"])
    V_raw_np = to_1d_numpy(data_elec["电压(V)"])

    T1_raw_np = to_1d_numpy(data_temp["U1_19"])
    T2_raw_np = to_1d_numpy(data_temp["U1_11"])
    T_amb = 25.0

    t = torch.tensor(t_np, dtype=DTYPE, device=device)
    I_raw = torch.tensor(I_raw_np, dtype=DTYPE, device=device)
    V_raw = torch.tensor(V_raw_np, dtype=DTYPE, device=device)
    T1_raw = torch.tensor(T1_raw_np, dtype=DTYPE, device=device)
    T2_raw = torch.tensor(T2_raw_np, dtype=DTYPE, device=device)

    # =============================================================
    # 2. 定义物理坐标系统
    # =============================================================
    print("2. 生成 2D 物理空间网格...")
    x_vals = np.arange(0, 100 + 2, 2, dtype=np.float64)
    y_vals = np.arange(0, 140 + 2, 2, dtype=np.float64)
    X_grid, Y_grid = np.meshgrid(x_vals, y_vals)

    Coords_np = np.array(
        [
            [14, 10],
            [31, 7],
            [43, 65],
            [57, 65],
            [72, 123],
            [87, 124],
        ],
        dtype=np.float64,
    )
    Coords = torch.tensor(Coords_np, dtype=DTYPE, device=device)

    # =============================================================
    # 3. 基于 Bernardi 方程计算发热量 Q
    # =============================================================
    print("3. 计算内部发热功率 Q")
    Q_capacity = 30.0

    soc_points = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0], dtype=np.float64)
    ocv_points = np.array([3.432, 3.3304, 3.3297, 3.3237, 3.3082, 3.2965, 3.2903, 3.2789, 3.2550, 3.2169, 3.0716], dtype=np.float64)

    dEdT_soc = np.array(
        [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
         0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0],
        dtype=np.float64,
    )
    dEdT_val = np.array(
        [-0.70, -0.26, -0.12, -0.07, -0.09, -0.08, 0.00, 0.02, 0.155, 0.21,
         0.185, 0.175, 0.168, 0.115, 0.095, 0.071, 0.045, 0.035, 0.091, -0.20, -0.40],
        dtype=np.float64,
    ) * 1e-3

    I_calc_np = I_raw_np.copy()
    mask_low_v = V_raw_np < 3.0
    if np.any(mask_low_v) and np.mean(I_raw_np[mask_low_v]) > 0:
        I_calc_np = -I_calc_np

    soc_t_np = 1.0 + np.cumsum(I_calc_np * dt) / 3600.0 / Q_capacity
    soc_t_np = np.clip(soc_t_np, 0.0, 1.0)

    E_t_np = pchip_eval(soc_points, ocv_points, soc_t_np, extrapolate=True)
    F_dedt_np = pchip_eval(dEdT_soc, dEdT_val, soc_t_np, extrapolate=True)

    Q_np = I_calc_np * (E_t_np - V_raw_np) - I_calc_np * (T1_raw_np + 273.15) * F_dedt_np
    Q_np[Q_np < 0] = 0.0

    Q = torch.tensor(Q_np, dtype=DTYPE, device=device)
    Q = matlab_movmean_centered(Q, 20)

    # =============================================================
    # 4. DE 算法辨识三阶 RC 物理热网络参数
    # =============================================================
    print("4. 启动 DE 算法，逆向辨识三阶物理模型参数...")
    dT2_target = T2_raw - T_amb
    dT1_input = T1_raw - T_amb
    Q_input = Q

    Cs1 = 980.165 * 0.685 * 0.2
    Cs2 = 959.932 * 0.685 * 0.2

    P, BestFitness = differential_evolution_identification(
        Cs1=Cs1, Cs2=Cs2, Q_input=Q_input,
        dT1_input=dT1_input, dT2_target=dT2_target,
        t=t, dt=dt, seed=args.seed,
        population_size=args.population, max_iter=args.max_iter,
        progress_every=args.progress_every,
    )

    print(f"  极耳表面热容 Cs1 : {Cs1:.2f} J/K (固定值)")
    print(f"  底部表面热容 Cs2 : {Cs2:.2f} J/K (固定值)")
    print("\n【DE 辨识参数】:")
    print(f"  内部核心热容 Ci  : {P[0].item():10.4f} J/K")
    print(f"  内-极耳传导热阻 Ri1: {P[1].item():10.4f} K/W")
    print(f"  内-底部传导热阻 Ri2: {P[2].item():10.4f} K/W")
    print(f"  极耳对流散热阻 Ro1: {P[3].item():10.4f} K/W")
    print(f"  底部对流散热阻 Ro2: {P[4].item():10.4f} K/W")
    print(f"  极耳-底部表面热阻 Rs : {P[5].item():10.4f} K/W")
    print(f"\n【优化评价指标】:")
    print(f"  辨识阶段最小 Cost : {BestFitness:.6f}")
    print("================================================\n")

    # =============================================================
    # 5. 在线自适应状态观测器与干扰观测器
    # =============================================================
    print("5. 启动 自适应状态-干扰双观测算法 (State-NDOB-RBF)...")
    T1_clean = T1_raw
    dT1_clean_input = T1_clean - T_amb

    dT2_sim = torch.zeros(N, dtype=DTYPE, device=device)
    dT1_sim = torch.zeros(N, dtype=DTYPE, device=device)
    dT_in = torch.zeros(N, dtype=DTYPE, device=device)

    Ci, Ri1, Ri2, Ro1, Ro2, Rs = P

    a11 = -1 / (Cs1 * Ri1) - 1 / (Cs1 * Ro1) - 1 / (Cs1 * Rs)
    a12 = 1 / (Cs1 * Rs)
    a13 = 1 / (Cs1 * Ri1)
    a21 = 1 / (Cs2 * Rs)
    a22 = -1 / (Cs2 * Ri2) - 1 / (Cs2 * Ro2) - 1 / (Cs2 * Rs)
    a23 = 1 / (Cs2 * Ri2)
    a31 = 1 / (Ci * Ri1)
    a32 = 1 / (Ci * Ri2)
    a33 = -1 / (Ci * Ri1) - 1 / (Ci * Ri2)
    b3 = 1 / Ci

    F1 = 0.2
    l2 = 0.8
    l3 = 0.8
    F2 = l2 * F1
    F3 = l3 * F1

    lambda1 = 0.05
    lambda2 = 0.05
    lambda3 = 0.05

    num_nodes = 20
    c_rbf = torch.linspace(-10, 60, num_nodes, dtype=DTYPE, device=device)
    b_rbf = 5.0
    theta = torch.zeros(num_nodes, dtype=DTYPE, device=device)
    Gamma = 0.00001
    sigma = 0.2

    w1 = dT1_clean_input[0].clone()
    w2 = dT2_target[0].clone()
    w3 = dT1_clean_input[0].clone()

    epsilon1_hat = torch.tensor(0.0, dtype=DTYPE, device=device)
    epsilon2_hat = torch.tensor(0.0, dtype=DTYPE, device=device)
    epsilon3_hat = torch.tensor(0.0, dtype=DTYPE, device=device)

    x1_hat = w1.clone()
    x2_hat = w2.clone()
    x3_hat = w3.clone()

    for k in range(1, N):
        if bool(t[k] - t[k - 1] > 10):
            w1 = dT1_clean_input[k].clone()
            w2 = dT2_target[k].clone()
            w3 = dT1_clean_input[k].clone()

            x1_hat = w1.clone()
            x2_hat = w2.clone()
            x3_hat = w3.clone()

            epsilon1_hat = torch.tensor(0.0, dtype=DTYPE, device=device)
            epsilon2_hat = torch.tensor(0.0, dtype=DTYPE, device=device)
            epsilon3_hat = torch.tensor(0.0, dtype=DTYPE, device=device)

            dT1_sim[k] = x1_hat
            dT2_sim[k] = x2_hat
            dT_in[k] = x3_hat
            continue

        u_k = Q_input[k - 1]
        x1_meas = dT1_clean_input[k]

        e1 = x1_meas - w1

        phi_rbf = torch.exp(-((x1_meas - c_rbf) ** 2) / (2 * b_rbf ** 2))
        f_nn = torch.dot(theta, phi_rbf)

        d1_hat = epsilon1_hat + lambda1 * x1_meas
        d2_hat = epsilon2_hat + lambda2 * x2_hat
        d3_hat = epsilon3_hat + lambda3 * x3_hat

        dot_epsilon1 = -lambda1 * (a11 * x1_meas + a12 * x2_hat + a13 * x3_hat + d1_hat + f_nn)
        dot_epsilon2 = -lambda2 * (a21 * x1_meas + a22 * x2_hat + a23 * x3_hat + d2_hat)
        dot_epsilon3 = -lambda3 * (a31 * x1_meas + a32 * x2_hat + a33 * x3_hat + b3 * u_k + d3_hat)

        dot_w1 = a11 * x1_meas + a12 * x2_hat + a13 * x3_hat + d1_hat + f_nn + F1 * e1
        dot_w2 = a21 * x1_meas + a22 * x2_hat + a23 * x3_hat + d2_hat + F2 * e1
        dot_w3 = a31 * x1_meas + a32 * x2_hat + a33 * x3_hat + b3 * u_k + d3_hat + F3 * e1

        dot_theta = Gamma * (e1 * phi_rbf - sigma * theta)

        w1 = w1 + dot_w1 * dt
        w2 = w2 + dot_w2 * dt
        w3 = w3 + dot_w3 * dt

        epsilon1_hat = epsilon1_hat + dot_epsilon1 * dt
        epsilon2_hat = epsilon2_hat + dot_epsilon2 * dt
        epsilon3_hat = epsilon3_hat + dot_epsilon3 * dt

        theta = theta + dot_theta * dt

        x1_hat = w1
        x2_hat = w2 + l2 * e1
        x3_hat = w3 + l3 * e1

        dT1_sim[k] = x1_hat
        dT2_sim[k] = x2_hat
        dT_in[k] = x3_hat

    T2_virtual = dT2_sim + T_amb
    print("   -> 在线自适应复合观测器 (State + NDOB + RBF) 运行完毕。")

    # =============================================================
    # 6. PINN 训练数据准备（替换 POD 模态提取）
    # =============================================================
    print("6. 准备 PINN 训练数据...")

    S_matrix_offline = torch.stack(
        [
            torch.tensor(to_1d_numpy(data_temp["U1_11"]), dtype=DTYPE, device=device),
            torch.tensor(to_1d_numpy(data_temp["U1_13"]), dtype=DTYPE, device=device),
            torch.tensor(to_1d_numpy(data_temp["U1_15"]), dtype=DTYPE, device=device),
            torch.tensor(to_1d_numpy(data_temp["U1_17"]), dtype=DTYPE, device=device),
            torch.tensor(to_1d_numpy(data_temp["U1_19"]), dtype=DTYPE, device=device),
            torch.tensor(to_1d_numpy(data_temp["U1_21"]), dtype=DTYPE, device=device),
        ],
        dim=0,
    )  # (6, N)

    # Normalization constants
    x_max = 100.0
    y_max = 140.0
    t_max = float(t[-1].item())
    q_max = float(Q.max().item())
    t_norm_const = t_max if t_max > 0 else 1.0
    q_norm_const = q_max if q_max > 0 else 1.0

    T_max = float(S_matrix_offline.max().item())
    T_min = float(S_matrix_offline.min().item())
    T_norm_scale = T_max - T_min if (T_max - T_min) > 1e-6 else 1.0
    T_norm_offset = T_min

    # Build full dataset: for each of 6 sensors, all N time steps
    # shape: (6 * N, 4) inputs, (6 * N,) targets
    sensor_coords = Coords  # (6, 2)
    t_repeated = t.unsqueeze(0).expand(6, N)  # (6, N)
    q_repeated = Q.unsqueeze(0).expand(6, N)  # (6, N)
    x_repeated = sensor_coords[:, 0:1].expand(6, N)  # (6, N)
    y_repeated = sensor_coords[:, 1:2].expand(6, N)  # (6, N)

    # Flatten to (6*N,)
    x_flat_norm = (x_repeated.reshape(-1) / x_max).to(dtype=DTYPE, device=device)
    y_flat_norm = (y_repeated.reshape(-1) / y_max).to(dtype=DTYPE, device=device)
    t_flat_norm = (t_repeated.reshape(-1) / t_norm_const).to(dtype=DTYPE, device=device)
    q_flat_norm = (q_repeated.reshape(-1) / q_norm_const).to(dtype=DTYPE, device=device)
    T_flat = S_matrix_offline.reshape(-1).clone()
    T_flat_norm = (T_flat - T_norm_offset) / T_norm_scale

    # Full-field grid points for prediction (normalized)
    grid_points_np = np.column_stack((X_grid.ravel(order="F"), Y_grid.ravel(order="F")))
    n_grid = grid_points_np.shape[0]
    x_grid_norm = torch.tensor(grid_points_np[:, 0] / x_max, dtype=DTYPE, device=device)
    y_grid_norm = torch.tensor(grid_points_np[:, 1] / y_max, dtype=DTYPE, device=device)

    print(f"  训练数据: {x_flat_norm.shape[0]} 个样本 (6传感器 x {N} 时刻)")
    print(f"  全场网格: {n_grid} 个点")

    # =============================================================
    # 7. PINN 训练 + 全场预测（替换 Gappy POD 重构）
    # =============================================================
    print("7. 训练 PINN 二维温度场重构模型...")

    # Thermal parameters (literature values)
    k = 1.0          # W/(m·K) thermal conductivity
    rho_cp = 2.0e6   # J/(m³·K) volumetric heat capacity
    alpha = k / rho_cp  # m²/s thermal diffusivity

    # Source term scaling: Q is total power (W), convert to volumetric (W/m³)
    battery_area = 0.1 * 0.14  # m² (100mm × 140mm)
    battery_thickness = 0.015  # m (15mm)
    battery_volume = battery_area * battery_thickness  # m³

    model = PINN().to(device=device, dtype=DTYPE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    n_epochs = 5000
    batch_size_data = 512
    batch_size_phys = 256
    lambda_physics = 0.1
    total_samples = x_flat_norm.shape[0]

    best_loss = float("inf")
    best_state = None
    patience = 1000
    patience_counter = 0

    t0_train = time.perf_counter()

    # Re-enable gradients inside @torch.no_grad decorated run()
    torch.set_grad_enabled(True)

    for epoch in range(1, n_epochs + 1):
        model.train()

        # --- Data loss: random mini-batch from 6 sensor points ---
        idx_data = torch.randint(0, total_samples, (batch_size_data,), device=device)
        x_batch = x_flat_norm[idx_data]
        y_batch = y_flat_norm[idx_data]
        t_batch = t_flat_norm[idx_data]
        q_batch = q_flat_norm[idx_data]
        T_target = T_flat_norm[idx_data]

        T_pred_data = model(x_batch, y_batch, t_batch, q_batch)
        loss_data = torch.mean((T_pred_data - T_target) ** 2)

        # --- Physics loss: random collocation points in domain ---
        x_col = torch.rand(batch_size_phys, dtype=DTYPE, device=device)
        y_col = torch.rand(batch_size_phys, dtype=DTYPE, device=device)
        t_col = torch.rand(batch_size_phys, dtype=DTYPE, device=device)

        # Map normalized t_col to time index for Q lookup
        t_idx = torch.clamp((t_col * (N - 1)).long(), 0, N - 1)
        q_col = Q[t_idx] / (q_norm_const * battery_volume)

        # Denormalize x, y to physical coordinates for physics computation
        x_col_phys = x_col * x_max
        y_col_phys = y_col * y_max
        t_col_phys = t_col * t_norm_const

        loss_phys = pinn_physics_loss(model, x_col_phys, y_col_phys, t_col_phys, q_col, alpha, rho_cp)

        # --- Total loss ---
        loss = loss_data + lambda_physics * loss_phys

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # --- Progress ---
        if epoch == 1 or epoch % 500 == 0 or epoch == n_epochs:
            elapsed = time.perf_counter() - t0_train
            print(
                f"  Epoch {epoch:5d}/{n_epochs} | "
                f"Loss: {loss.item():.6f} | "
                f"Data: {loss_data.item():.6f} | "
                f"Physics: {loss_phys.item():.6f} | "
                f"{elapsed:.1f}s"
            )

        # --- Early stopping ---
        if loss.item() < best_loss - 1e-7:
            best_loss = loss.item()
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    elapsed_train = time.perf_counter() - t0_train
    print(f"  训练完成，耗时 {elapsed_train:.1f}s，最佳 Loss: {best_loss:.6f}")

    torch.set_grad_enabled(False)

    # --- Full-field prediction ---
    print("  生成全场温度预测...")
    model.eval()
    T_Recon_2D = torch.zeros((n_grid, N), dtype=DTYPE, device=device)

    with torch.no_grad():
        for k in range(N):
            t_k = torch.full((n_grid,), t[k].item() / t_norm_const, dtype=DTYPE, device=device)
            q_k = torch.full((n_grid,), Q[k].item() / q_norm_const, dtype=DTYPE, device=device)
            T_norm_pred = model(x_grid_norm, y_grid_norm, t_k, q_k)
            T_Recon_2D[:, k] = T_norm_pred * T_norm_scale + T_norm_offset

    # --- Sensor prediction ---
    T_Recon_6 = torch.zeros((6, N), dtype=DTYPE, device=device)
    with torch.no_grad():
        for i in range(6):
            x_i = torch.full((N,), Coords[i, 0].item() / x_max, dtype=DTYPE, device=device)
            y_i = torch.full((N,), Coords[i, 1].item() / y_max, dtype=DTYPE, device=device)
            t_i = t / t_norm_const
            q_i = Q / q_norm_const
            T_norm_sensor = model(x_i, y_i, t_i, q_i)
            T_Recon_6[i, :] = T_norm_sensor * T_norm_scale + T_norm_offset

    # =============================================================
    # 8. PINN 验证与评价指标（修改版）
    # =============================================================
    Error_T2_Obs = T2_raw - T2_virtual
    RMSE_T2_Obs = torch.sqrt(torch.mean(Error_T2_Obs ** 2))
    MSE_T2_Obs = torch.mean(Error_T2_Obs ** 2)
    MAXE_T2_Obs = torch.max(torch.abs(Error_T2_Obs))
    MAE_T2_Obs = torch.mean(torch.abs(Error_T2_Obs))

    # 6-point PINN fitting error (all sensors used in training for Phase A)
    Error_6 = S_matrix_offline - T_Recon_6
    RMSE_6 = torch.sqrt(torch.mean(Error_6.reshape(-1) ** 2))
    MSE_6 = torch.mean(Error_6.reshape(-1) ** 2)
    MAE_6 = torch.mean(torch.abs(Error_6.reshape(-1)))
    MAXE_6 = torch.max(torch.abs(Error_6.reshape(-1)))

    print("\n====== 第一层：NDOB-RBF 状态观测器精度评估 =====")
    print("  仅评估虚拟重构低温点 T2 (U1-11) 与隐藏真值的偏差：")
    print(f"  MAE  (平均绝对误差): {MAE_T2_Obs.item():.4f} °C")
    print(f"  RMSE (均方根误差):   {RMSE_T2_Obs.item():.4f} °C")
    print(f"  MSE  (均方误差):     {MSE_T2_Obs.item():.4f} °C^2")
    print(f"  MAXE (最大绝对误差): {MAXE_T2_Obs.item():.4f} °C")

    print("\n====== 第二层：PINN 6 点训练全场拟合精度评估 =====")
    print("  PINN 在 6 个测点上的整体拟合误差：")
    print(f"  MAE  (平均绝对误差): {MAE_6.item():.4f} °C")
    print(f"  RMSE (均方根误差):   {RMSE_6.item():.4f} °C")
    print(f"  MSE  (均方误差):     {MSE_6.item():.4f} °C^2")
    print(f"  MAXE (最大绝对误差): {MAXE_6.item():.4f} °C")
    print("============================================================\n")

    max_idx = int(torch.argmax(torch.abs(T1_raw - T2_raw)).item())
    T_snapshot = T_Recon_2D[:, max_idx].detach().cpu().numpy()
    T_snapshot_grid = np.reshape(T_snapshot, X_grid.shape, order="F")

    t_cpu = t.detach().cpu().numpy()
    T1_cpu = T1_raw.detach().cpu().numpy()
    T2_cpu = T2_raw.detach().cpu().numpy()
    T2_virtual_cpu = T2_virtual.detach().cpu().numpy()

    fig = plt.figure(figsize=(14, 4.5), facecolor="white")

    ax1 = fig.add_subplot(1, 3, 1)
    ax1.plot(t_cpu, T1_cpu, "r", linewidth=1.5)
    ax1.legend(["高温极耳 T1 (U1-19)"], loc="best")
    ax1.set_title("唯一的物理传感器输入")
    ax1.set_xlabel("测试时间 (s)")
    ax1.set_ylabel("温度 (°C)")
    ax1.grid(True)
    ax1.set_xlim([0, np.max(t_cpu)])

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.plot(t_cpu, T2_cpu, "b", linewidth=1.5)
    ax2.plot(t_cpu, T2_virtual_cpu, "g--", linewidth=2)
    ax2.legend(["被隐藏的真实 T2", "在线虚拟重构 T2"], loc="best")
    ax2.set_title(f"观测器对低温端(U1-11)盲猜\n(RMSE: {RMSE_T2_Obs.item():.4f} °C)")
    ax2.set_xlabel("测试时间 (s)")
    ax2.set_ylabel("温度 (°C)")
    ax2.grid(True)
    ax2.set_xlim([0, np.max(t_cpu)])

    ax3 = fig.add_subplot(1, 3, 3)
    cf = ax3.contourf(X_grid, Y_grid, T_snapshot_grid, 100, cmap="autumn_r")
    cbar = fig.colorbar(cf, ax=ax3)
    cbar.set_label("温度 (°C)")

    ax3.plot(Coords_np[4, 0], Coords_np[4, 1], "ro", markerfacecolor="w", markersize=10, linewidth=2)
    ax3.plot(Coords_np[0, 0], Coords_np[0, 1], "g^", markerfacecolor="w", markersize=9, linewidth=2)
    ax3.plot(Coords_np[[1, 2, 3, 5], 0], Coords_np[[1, 2, 3, 5], 1], "kx", markersize=8, linewidth=2)

    ax3.set_title(f"PINN 全场重构 (第 {t_cpu[max_idx]:.0f} 秒)")
    ax3.set_xlabel("电池宽度 X (mm)")
    ax3.set_ylabel("电池高度 Y (mm)")
    ax3.set_aspect("equal", adjustable="box")
    ax3.autoscale(enable=True, tight=True)

    fig.tight_layout()

    if args.save_fig:
        fig.savefig(args.save_fig, dpi=args.dpi, bbox_inches="tight")
        print(f"\n图像已保存：{args.save_fig}")

    if args.save_npz:
        np.savez(
            args.save_npz,
            t=t_cpu,
            T1_raw=T1_cpu,
            T2_raw=T2_cpu,
            T2_virtual=T2_virtual_cpu,
            T_Recon_6=T_Recon_6.detach().cpu().numpy(),
            T_Recon_2D=T_Recon_2D.detach().cpu().numpy(),
            X_grid=X_grid,
            Y_grid=Y_grid,
            Coords=Coords_np,
            BestTheta=P.detach().cpu().numpy(),
            BestFitness=np.array(BestFitness, dtype=np.float64),
            metrics=np.array(
                [
                    MAE_T2_Obs.item(),
                    RMSE_T2_Obs.item(),
                    MSE_T2_Obs.item(),
                    MAXE_T2_Obs.item(),
                    MAE_6.item(),
                    RMSE_6.item(),
                    MSE_6.item(),
                    MAXE_6.item(),
                ],
                dtype=np.float64,
            ),
        )
        print(f"结果已保存：{args.save_npz}")

    if args.show:
        plt.show()
    else:
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PINN 锂电池二维温度场重构脚本")
    parser.add_argument("--record", default="cycle_record.csv", help="电学数据 CSV")
    parser.add_argument("--temp", default="cycle_temp_6nodes.csv", help="6 节点温度数据 CSV")
    parser.add_argument("--device", default="cpu", help="torch device")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    parser.add_argument("--population", type=int, default=80, help="DE 种群规模")
    parser.add_argument("--max-iter", type=int, default=100, help="DE 最大迭代次数")
    parser.add_argument("--progress-every", type=int, default=10, help="DE 进度打印间隔")
    parser.add_argument("--save-fig", default="6_pinn_temperature_reconstruction.png", help="输出图像路径")
    parser.add_argument("--save-npz", default="", help="保存重构结果 npz")
    parser.add_argument("--dpi", type=int, default=160, help="保存图像 dpi")
    parser.add_argument("--show", action="store_true", help="显示 matplotlib 窗口")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
