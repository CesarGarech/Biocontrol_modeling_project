"""
Analytic bioreactor model — fallback when DWSIM 10 is not available.

Uses exactly the balances documented for the DWSIM 10 Bioreactor, so the two
are comparable (glucose → ethanol, S. cerevisiae, anaerobic):

μ: Monod · Contois · Moser · Haldane.   D = Q/V.   Concentrations in g/L (= kg/m³).

Continuous (chemostat) steady state.

Gas and heat (not in the DWSIM anaerobic model, added for the SCADA twin):
    CO₂ from a carbon balance  0.400·ΔS = 0.521·P + 0.488·X + 0.273·CO₂
    (C mass fractions of glucose, ethanol, biomass CH1.8O0.5N0.2, CO₂)
    Q_ferm = (P·Q / 92.14 g/mol) · |ΔH_r|,  ΔH_r ≈ −69 kJ/mol glucose
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

C_GLC, C_ETOH, C_X, C_CO2 = 72.06 / 180.16, 24.02 / 46.07, 12.01 / 24.63, 12.01 / 44.01
MW_GLC_TO_2ETOH = 0.09214            # kg ethanol per mol glucose fermented (2 × 46.07 g)


@dataclass
class BioParams:
    feed_kgh: float = 3600.0
    S_in: float = 100.0              # g/L
    rho: float = 1000.0              # kg/m3
    volume_m3: float = 50.0
    T_C: float = 30.0
    mode: str = "Continuous"         # Continuous | Batch
    batch_h: float = 24.0
    kinetic_model: str = "Monod"     # Monod | Contois | Moser | Haldane
    mu_max: float = 0.45             # 1/h
    Ks: float = 0.5                  # g/L  (Contois: g/g)
    Ki: float = 150.0                # g/L  (Haldane)
    n: float = 1.0                   # Moser exponent
    Yxs: float = 0.10
    Yps: float = 0.45
    ms: float = 0.0                  # g/g/h
    kd: float = 0.0                  # 1/h
    X0: float = 1.0                  # g/L inoculum (dynamic / batch)
    dH_kJmol: float = -69.0


def mu_fn(p: BioParams, S: float, X: float = 1.0) -> float:
    S = max(S, 0.0)
    m = p.kinetic_model
    if m == "Contois":
        return p.mu_max * S / (p.Ks * max(X, 1e-12) + S)
    if m == "Moser":
        return p.mu_max * S ** p.n / (p.Ks + S ** p.n)
    if m == "Haldane":
        return p.mu_max * S / (p.Ks + S + S * S / p.Ki)
    return p.mu_max * S / (p.Ks + S)


def _residual_S(p: BioParams, mu: float) -> Optional[float]:
    """Steady-state S for μ = mu (None if unattainable → washout)."""
    m = p.kinetic_model
    if mu >= p.mu_max:
        return None
    if m == "Monod":
        return p.Ks * mu / (p.mu_max - mu)
    if m == "Moser":
        return (p.Ks * mu / (p.mu_max - mu)) ** (1.0 / p.n)
    if m == "Haldane":                       # (μ/Ki)S² + (μ−μmax)S + μKs = 0, stable root
        a, b, c = mu / p.Ki, mu - p.mu_max, mu * p.Ks
        disc = b * b - 4 * a * c
        return None if disc < 0 else (-b - np.sqrt(disc)) / (2 * a)
    return None                              # Contois handled separately


def _derived(p: BioParams, Q: float, S: float, X: float, P: float, mu: float) -> dict:
    dS = p.S_in - S
    co2_gL = (C_GLC * dS - C_ETOH * P - C_X * X) / C_CO2
    carbon_ok = co2_gL >= -1e-9
    co2_kgh = max(co2_gL, 0.0) * Q
    feed = Q * p.rho
    q_met = (P * Q / MW_GLC_TO_2ETOH) * abs(p.dH_kJmol) / 3600.0      # kW
    D = Q / p.volume_m3
    return {
        "Q_m3h": Q, "D_h": D, "tau_h": 1 / D if D > 0 else np.inf, "mu_h": mu,
        "S_gL": S, "X_gL": X, "P_gL": P,
        "F_feed_kgh": feed, "F_gas_kgh": co2_kgh, "F_broth_kgh": feed - co2_kgh,
        "etoh_kgh": P * Q, "glc_in_kgh": p.S_in * Q, "glc_out_kgh": S * Q, "x_kgh": X * Q,
        "conversion_pct": dS / p.S_in * 100 if p.S_in > 0 else 0.0,
        "yield_ps": P / dS if dS > 1e-9 else 0.0,
        "yield_theor_pct": (P / dS / 0.511 * 100) if dS > 1e-9 else 0.0,
        "productivity_gLh": P * D,
        "Q_ferm_kW": q_met, "carbon_balance_ok": carbon_ok,
    }


def chemostat_steady_state(p: BioParams) -> dict:
    Q = p.feed_kgh / p.rho
    D = Q / p.volume_m3
    mu = D + p.kd
    washout = {"washout": True, **_derived(p, Q, p.S_in, 0.0, 0.0, 0.0)}
    if p.kinetic_model == "Contois":
        def g(S):   # μ(S, X(S)) − μ
            X = D * (p.S_in - S) / (mu / p.Yxs + p.ms)
            return mu_fn(p, S, X) - mu
        try:
            S = brentq(g, 1e-9, p.S_in - 1e-9)
        except ValueError:
            return washout
    else:
        S = _residual_S(p, mu)
        if S is None or S >= p.S_in:
            return washout
    X = D * (p.S_in - S) / (mu / p.Yxs + p.ms)
    if X <= 0:
        return washout
    P = p.Yps * mu * X / (p.Yxs * D)
    return {"washout": False, **_derived(p, Q, S, X, P, mu)}


def simulate_dynamic(p: BioParams, t_end_h: float, continuous: bool = True,
                     S0: Optional[float] = None, n_eval: int = 400) -> pd.DataFrame:
    """Integrate the ODEs from an inoculated reactor (start-up or batch)."""
    D = (p.feed_kgh / p.rho / p.volume_m3) if continuous else 0.0

    def rhs(_t, y):
        X, S, P = np.maximum(y, 0.0)
        mu = mu_fn(p, S, X)
        return [mu * X - p.kd * X - D * X,
                -mu * X / p.Yxs - p.ms * X + D * (p.S_in - S),
                p.Yps * mu * X / p.Yxs - D * P]

    y0 = [p.X0, p.S_in if S0 is None else S0, 0.0]
    t = np.linspace(0, t_end_h, n_eval)
    sol = solve_ivp(rhs, (0, t_end_h), y0, t_eval=t, method="LSODA", rtol=1e-7, atol=1e-9)
    X, S, P = np.maximum(sol.y, 0.0)
    mu = np.array([mu_fn(p, s, x) for s, x in zip(S, X)])
    return pd.DataFrame({"t_h": sol.t, "X_gL": X, "S_gL": S, "P_gL": P, "mu_h": mu})


def batch_cycle(p: BioParams) -> dict:
    """Cycle-averaged batch: final X, S, P; flowsheet flow Q_eff = V / t_b."""
    traj = simulate_dynamic(p, p.batch_h, continuous=False)
    last = traj.iloc[-1]
    Q_eff = p.volume_m3 / p.batch_h
    out = _derived(p, Q_eff, last.S_gL, last.X_gL, last.P_gL, float(traj.mu_h.mean()))
    out.update({"washout": False, "D_h": 0.0, "tau_h": p.batch_h,
                "productivity_gLh": last.P_gL / p.batch_h,
                "Q_eff_vs_feed_pct": (Q_eff * p.rho / p.feed_kgh - 1) * 100})
    return out


def run_bio_model(p: BioParams) -> dict:
    res = batch_cycle(p) if p.mode == "Batch" else chemostat_steady_state(p)
    res.update({"source": "analytic", "params": asdict(p)})
    return res


def operating_curve(p: BioParams, n: int = 120) -> pd.DataFrame:
    """Steady state vs dilution rate (classic chemostat curve)."""
    mu_sin = mu_fn(p, p.S_in, 1.0)
    Ds = np.linspace(0.005, max(mu_sin * 1.05, 0.02), n)
    rows = []
    for D in Ds:
        q = BioParams(**{**asdict(p), "feed_kgh": D * p.volume_m3 * p.rho})
        r = chemostat_steady_state(q)
        rows.append({"D_h": D, "S_gL": r["S_gL"], "X_gL": r["X_gL"], "P_gL": r["P_gL"],
                     "productivity_gLh": r["productivity_gLh"]})
    return pd.DataFrame(rows)
