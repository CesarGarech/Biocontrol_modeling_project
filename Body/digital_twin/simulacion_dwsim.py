"""
Digital Twin — Distillation column — DWSIM Interactive Simulation
=================================================================
Feed conditions + shortcut-column specs → DWSIM 10 ShortcutColumn (live) or the
Fenske–Underwood–Gilliland–Kirkbride analytic model (fallback).
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.optimize import brentq as _brentq

from Body.digital_twin.common import SIM_DIR  # noqa: F401
from Body.digital_twin.common import plot_summary_bars
import config as _cfg  # noqa: E402

try:
    from dwsim_interface import DWSIMInterface  # noqa: E402
    from dwsim_data_generator import validate_dwsim_installation  # noqa: E402
    _DWSIM_IMPORTS_OK = True
except Exception as _exc:  # noqa: BLE001
    _DWSIM_IMPORTS_OK = False
    _IMPORT_ERR = str(_exc)

    def validate_dwsim_installation(simulation_file=None):  # type: ignore[misc]
        return False, f"DWSIM modules could not be imported: {_IMPORT_ERR}"

# ── physical constants ───────────────────────────────────────────────────────
_MW_ETHANOL, _MW_WATER = 46.068, 18.015          # g/mol
_DHV_ETHANOL, _DHV_WATER = 38_560.0, 40_650.0    # kJ/kmol
_CP_ETH_L, _CP_WAT_L = 112.4, 75.3               # kJ/(kmol·°C)
_R_GAS = 8.314                                   # J/(mol·K)
_P_ATM_BAR = 1.01325

# Ethanol–water bubble point at 1 atm (x_EtOH liquid, T °C) — Perry's handbook
_TX_X = np.array([0, .019, .0721, .0966, .1238, .1661, .2337, .2608, .3273, .3965,
                  .5079, .5198, .5732, .6763, .7472, .8943, 1.0])
_TX_T = np.array([100, 95.5, 89.0, 86.7, 85.3, 84.1, 82.7, 82.3, 81.5, 80.7,
                  79.8, 79.7, 79.3, 78.74, 78.41, 78.15, 78.3])

_DEFAULT_LK_BOT = 0.01
_DEFAULT_HK_DIST = 0.20           # x_D,EtOH = 0.80 (target, below azeotrope)
_DEFAULT_BETA = 1.3
_DEFAULT_P_COND_BAR = 1.013
_DEFAULT_P_REB_BAR = 1.10
_DEFAULT_TRAY_HEIGHT_M = 0.60
_CONDENSER_OPTIONS = ["Total", "Partial"]


def _mw(x):
    return x * _MW_ETHANOL + (1 - x) * _MW_WATER


def _dhv(x):
    return x * _DHV_ETHANOL + (1 - x) * _DHV_WATER


def _cp_l(x):
    return x * _CP_ETH_L + (1 - x) * _CP_WAT_L


def bubble_point_C(x_eth: float, p_bar: float) -> float:
    """Bubble point of ethanol(x)–water at p_bar: 1-atm curve shifted with
    Clausius–Clapeyron using the mixture ΔHvap."""
    t0 = float(np.interp(np.clip(x_eth, 0, 1), _TX_X, _TX_T)) + 273.15
    inv_t = 1.0 / t0 - _R_GAS * np.log(max(p_bar, 1e-3) / _P_ATM_BAR) / _dhv(x_eth)
    return 1.0 / inv_t - 273.15


# ── FUG + Kirkbride ──────────────────────────────────────────────────────────

def _underwood_feed_eq(theta, alpha, z_lk, q):
    return alpha * z_lk / (alpha - theta) + (1.0 - z_lk) / (1.0 - theta) - (1.0 - q)


def _underwood_theta(alpha, z_lk, q):
    if abs(q - 1.0) < 1e-6:
        q = 1.0 + 1e-6
    lo, hi = 1.0 + 1e-9, alpha - 1e-9
    try:
        return _brentq(_underwood_feed_eq, lo, hi, args=(alpha, z_lk, q),
                       xtol=1e-12, rtol=1e-12, maxiter=500)
    except ValueError:
        return (lo + hi) / 2.0


def _r_min_underwood(alpha, z_lk, x_d_lk, q):
    theta = _underwood_theta(alpha, z_lk, q)
    rmin_p1 = alpha * x_d_lk / (alpha - theta) + (1.0 - x_d_lk) / (1.0 - theta)
    return max(rmin_p1 - 1.0, 0.01)


def _fenske_nmin(alpha, x_d_lk, x_b_lk):
    return np.log((x_d_lk / max(1 - x_d_lk, 1e-9)) * (max(1 - x_b_lk, 1e-9) / max(x_b_lk, 1e-9))) / np.log(alpha)


def _gilliland_n(n_min, r_min, r):
    x = float(np.clip((r - r_min) / (r + 1.0), 1e-6, 1 - 1e-6))
    y = float(np.clip(1 - np.exp(((1 + 54.4 * x) / (11 + 117.2 * x)) * (x - 1) / x ** 0.5),
                      1e-6, 1 - 1e-6))
    return (n_min + y) / (1 - y)


def _kirkbride_feed_tray(n_total, z_hk, z_lk, x_b_lk, x_d_hk, B, D):
    """(N_R/N_S) = [(z_HK/z_LK)(x_B,LK/x_D,HK)²(B/D)]^0.206  → tray from top."""
    arg = (z_hk / max(z_lk, 1e-9)) * (x_b_lk / max(x_d_hk, 1e-9)) ** 2 * (B / max(D, 1e-9))
    ratio = arg ** 0.206
    n_rect = ratio / (1 + ratio) * n_total
    return max(1, min(int(round(n_rect)), int(n_total) - 1))


def run_analytic_simulation(F_feed_kmolh, T_feed_C, P_feed_bar, x_eth, lk_bot, hk_dist,
                            reflux_value, reflux_mode="beta", P_cond_bar=1.013,
                            P_reb_bar=1.10, tray_height_m=0.6, condenser_type="Total",
                            alpha=2.2) -> dict:
    """FUG shortcut model.  reflux_mode: "beta" (R = β·R_min) or "actual"."""
    z_lk, z_hk, F = x_eth, 1 - x_eth, F_feed_kmolh
    x_d_lk, x_d_hk = 1 - hk_dist, hk_dist
    x_b_lk, x_b_hk = lk_bot, 1 - lk_bot
    if not (x_b_lk < z_lk < x_d_lk):
        raise ValueError(
            f"Infeasible specs: need x_B,LK ({x_b_lk:.3f}) < z_LK ({z_lk:.3f}) < x_D,LK ({x_d_lk:.3f}). "
            "The distillate must be richer in ethanol than the feed and the bottoms poorer; "
            f"lower x_B,LK below {z_lk:.3f} or x_D,HK below {1 - z_lk:.3f}.")
    D = F * (z_lk - x_b_lk) / (x_d_lk - x_b_lk)
    B = F - D

    p_col = 0.5 * (P_cond_bar + P_reb_bar)
    T_bp = bubble_point_C(z_lk, p_col)
    q = 1.0 + _cp_l(z_lk) * (T_bp - T_feed_C) / _dhv(z_lk)   # >1 subcooled, <1 superheated(approx)

    n_min = max(_fenske_nmin(alpha, x_d_lk, x_b_lk), 1.0)
    R_min = _r_min_underwood(alpha, z_lk, x_d_lk, q)
    R = reflux_value * R_min if reflux_mode == "beta" else reflux_value
    if R <= R_min:
        raise ValueError(f"Reflux R = {R:.3f} ≤ R_min = {R_min:.3f}: infinite stages.")
    N = _gilliland_n(n_min, R_min, R)
    if condenser_type == "Partial":
        N = max(N - 1, 1)
    N_int = max(int(np.ceil(N)), 2)
    feed_tray = _kirkbride_feed_tray(N_int, z_hk, z_lk, x_b_lk, x_d_hk, B, D)

    V_rect, L_rect = D * (R + 1), R * D
    V_strip = V_rect - F * (1 - q)
    Q_cond = V_rect * _dhv(x_d_lk) / 3600.0
    Q_reb = V_strip * _dhv(x_b_lk) / 3600.0

    F_kgh, D_kgh, B_kgh = F * _mw(z_lk), D * _mw(x_d_lk), B * _mw(x_b_lk)
    return {
        "source": "analytic",
        "F_feed_kmolh": F, "F_feed_kgh": F_kgh, "F_top_kmolh": D, "F_top_kgh": D_kgh,
        "F_bot_kmolh": B, "F_bot_kgh": B_kgh,
        "T_feed_C": T_feed_C, "T_top_C": bubble_point_C(x_d_lk, P_cond_bar),
        "T_bot_C": bubble_point_C(x_b_lk, P_reb_bar),
        "P_feed_bar": P_feed_bar, "P_cond_bar": P_cond_bar, "P_reb_bar": P_reb_bar,
        "Q_cond_kw": Q_cond, "Q_reb_kw": Q_reb,
        "reflux_ratio": R, "reflux_ratio_min": R_min, "beta": R / R_min,
        "n_min": n_min, "n_stages": float(N_int), "feed_tray": feed_tray,
        "tray_height_m": tray_height_m, "column_height_m": N_int * tray_height_m,
        "condenser_type": condenser_type,
        "x_eth_feed": z_lk, "x_eth_top": x_d_lk, "x_eth_bot": x_b_lk,
        "x_wat_feed": z_hk, "x_wat_top": x_d_hk, "x_wat_bot": x_b_hk,
        "q": q, "T_bubble_feed_C": T_bp, "V_kmolh": V_rect, "L_kmolh": L_rect,
        "V_strip_kmolh": V_strip, "alpha": alpha,
        "ethanol_recovery": D * x_d_lk / max(F * z_lk, 1e-9) * 100,
        "lk_bot": lk_bot, "hk_dist": hk_dist,
    }


def run_dwsim_simulation(lk="Ethanol", hk="Water", **kw) -> dict:
    """Live DWSIM 10 ShortcutColumn.  R sent to DWSIM is the ACTUAL reflux.
    In β mode a first solve gives DWSIM's own R_min, then R = β·R_min is
    applied and the column is solved again."""
    a = run_analytic_simulation(**kw)
    R = a["reflux_ratio"]
    with DWSIMInterface(_cfg.DWSIM_INSTALL_PATH) as dw:
        dw.load_simulation(_cfg.SIMULATION_FILE)
        dw.set_stream_conditions(
            _cfg.TAG_FEED, molar_flow=kw["F_feed_kmolh"], temperature=kw["T_feed_C"],
            pressure=kw["P_feed_bar"],
            composition={"Ethanol": kw["x_eth"], "Water": 1 - kw["x_eth"]})
        dw.set_column_parameters(
            _cfg.TAG_COLUMN, light_key=lk, heavy_key=hk, lk_bottoms=kw["lk_bot"],
            hk_distillate=kw["hk_dist"], reflux_ratio=R,
            condenser_pressure_bar=kw["P_cond_bar"], reboiler_pressure_bar=kw["P_reb_bar"],
            condenser_type=kw["condenser_type"], stage_height_m=kw["tray_height_m"])
        dw.run_simulation()

        # β mode: R must be β × DWSIM's OWN R_min (the analytic R_min uses a
        # constant α and is larger).  Read DWSIM's R_min and solve again.
        if kw.get("reflux_mode", "beta") == "beta":
            try:
                rmin_dw = dw.get_equipment_property(_cfg.TAG_COLUMN, "MinimumRefluxRatio")
            except Exception:  # noqa: BLE001
                rmin_dw = None
            if rmin_dw and rmin_dw > 0:
                R = kw["reflux_value"] * rmin_dw
                dw.set_column_parameters(_cfg.TAG_COLUMN, reflux_ratio=R)
                dw.run_simulation()

        def mfl(t): return dw.get_stream_property(t, "MassFlow") * 3600.0
        def nfl(t): return dw.get_stream_property(t, "MolarFlow") * 3.6
        def tC(t): return dw.get_stream_property(t, "Temperature") - 273.15
        def xe(t): return dw.get_stream_property(t, "MoleFraction", "Ethanol")

        tags = (_cfg.TAG_FEED, _cfg.TAG_TOP, _cfg.TAG_BOTTOM)
        (F_kgh, D_kgh, B_kgh), (F_n, D_n, B_n) = [mfl(t) for t in tags], [nfl(t) for t in tags]
        (T_f, T_t, T_b), (x_f, x_t, x_b) = [tC(t) for t in tags], [xe(t) for t in tags]
        P_f = dw.get_stream_property(_cfg.TAG_FEED, "Pressure") * 1e-5
        res = dw.get_column_results(_cfg.TAG_COLUMN)
        try:
            q_cond = abs(dw.get_equipment_property(_cfg.TAG_R_COND, "Duty"))
            q_reb = abs(dw.get_equipment_property(_cfg.TAG_Q_REB, "Duty"))
        except Exception:  # noqa: BLE001
            q_cond, q_reb = abs(res["DutyCondenser"] or 0), abs(res["DutyReboiler"] or 0)

    pick = lambda key, fb: res[key] if res.get(key) not in (None, 0.0) else fb  # noqa: E731
    n_st = pick("NumberOfStages", a["n_stages"])
    V = res["RectifyingVaporFlow"]
    L = res["RectifyingLiquidFlow"]
    return {
        **a, "source": "dwsim",
        "F_feed_kmolh": F_n, "F_feed_kgh": F_kgh, "F_top_kmolh": D_n, "F_top_kgh": D_kgh,
        "F_bot_kmolh": B_n, "F_bot_kgh": B_kgh,
        "T_feed_C": T_f, "T_top_C": T_t, "T_bot_C": T_b, "P_feed_bar": P_f,
        "Q_cond_kw": q_cond, "Q_reb_kw": q_reb,
        "reflux_ratio": pick("RefluxRatio", R),
        "reflux_ratio_min": pick("MinimumRefluxRatio", a["reflux_ratio_min"]),
        "n_min": pick("MinimumNumberOfStages", a["n_min"]),
        "n_stages": n_st, "feed_tray": pick("FeedStage", a["feed_tray"]),
        "column_height_m": pick("EstimatedHeight", n_st * kw["tray_height_m"]),
        "column_diameter_m": res.get("EstimatedDiameter"),
        "x_eth_feed": x_f, "x_eth_top": x_t, "x_eth_bot": x_b,
        "x_wat_feed": 1 - x_f, "x_wat_top": 1 - x_t, "x_wat_bot": 1 - x_b,
        "V_kmolh": V * 3.6 if V else a["V_kmolh"], "L_kmolh": L * 3.6 if L else a["L_kmolh"],
        "ethanol_recovery": D_n * x_t / max(F_n * x_f, 1e-9) * 100,
    }


# ── Streamlit page ───────────────────────────────────────────────────────────

def simulacion_dwsim_page():
    st.header("⚙️ DWSIM Interactive Simulation — Distillation Column")
    st.markdown("Configure **feed** and **shortcut column** in the sidebar, then press "
                "**🚀 Run Simulation**. DWSIM 10 is used when available; otherwise the "
                "**Fenske–Underwood–Gilliland–Kirkbride** model runs as fallback.")
    dwsim_ok, dwsim_msg = validate_dwsim_installation(_cfg.SIMULATION_FILE)
    (st.success if dwsim_ok else st.warning)(
        f"{'✅ DWSIM available' if dwsim_ok else '⚠️ DWSIM not available (F-U-G fallback)'} — {dwsim_msg}")
    st.markdown("---")

    st.subheader("Design Reference")
    st.caption(f"Flowsheet: `{os.path.basename(_cfg.SIMULATION_FILE)}` | Column **{_cfg.TAG_COLUMN}** | "
               f"Feed `{_cfg.TAG_FEED}` | Top `{_cfg.TAG_TOP}` | Bottom `{_cfg.TAG_BOTTOM}` | "
               f"Cond `{_cfg.TAG_R_COND}` | Reb `{_cfg.TAG_Q_REB}`")
    c1, c2, c3 = st.columns(3)
    c1.metric("Base feed flow", f"{_cfg.FLOW_FEED_BASE:,.0f} kg/h")
    c2.metric("Condenser (base)", f"{_cfg.Q_COND_BASE:,.1f} kW")
    c3.metric("EtOH target top", f"{_cfg.TARGET_ETHANOL_TOP*100:.0f} mol%")
    st.markdown("---")

    d = _cfg.DEFAULT_FEED_CONDITIONS
    with st.sidebar:
        st.header("🔧 Input Parameters")
        with st.expander("1. Feed Stream", expanded=True):
            F = st.number_input("Molar flow (kmol/h)", 1.0, 5000.0, float(d["molar_flow"]), 5.0, key="F")
            T = st.number_input("Temperature (°C)", 5.0, 150.0, float(d["temperature"]), 1.0, key="T")
            P = st.number_input("Pressure (bar)", 0.5, 50.0, float(d["pressure"]), 0.1, key="P")
        with st.expander("2. Molar Composition", expanded=True):
            x_eth = st.slider("Ethanol (mole fraction)", 0.01, 0.89,
                              float(d["composition"]["Ethanol"]), 0.01, key="xeth")
            st.markdown(f"**Water: `{1 - x_eth:.4f}`** *(auto)*")
        with st.expander("3. Key Components & Purity Specs", expanded=True):
            comps = ["Ethanol", "Water"]
            lk = st.selectbox("Light Key (LK)", comps, 0, key="lk")
            hk = st.selectbox("Heavy Key (HK)", [c for c in comps if c != lk], 0, key="hk")
            lk_bot = st.number_input(f"x_B,LK ({lk} in bottoms)", 0.0001, 0.20, _DEFAULT_LK_BOT,
                                     0.005, format="%.4f", key="lk_bot")
            hk_dist = st.number_input(f"x_D,HK ({hk} in distillate)", 0.01, 0.60, _DEFAULT_HK_DIST,
                                      0.01, format="%.4f", key="hk_dist",
                                      help="x_D,EtOH = 1 − x_D,HK. Keep x_D,EtOH < 0.894 (azeotrope).")
            # Live feasibility check (material balance needs x_B,LK < z_LK < x_D,LK)
            x_d_lk_live = 1.0 - hk_dist
            if lk_bot < x_eth < x_d_lk_live:
                st.caption(f"✅ Feasible: x_B,LK {lk_bot:.3f} < z {x_eth:.3f} < x_D,LK {x_d_lk_live:.3f}  ·  "
                           f"D ≈ {(x_eth - lk_bot) / (x_d_lk_live - lk_bot) * 100:.1f} % of feed")
            else:
                st.error(f"Infeasible: needs x_B,LK < {x_eth:.3f} (feed EtOH) and "
                         f"x_D,HK < {1 - x_eth:.3f}.")
        with st.expander("4. Reflux Ratio", expanded=True):
            mode = st.radio("Specify", ["β = R/R_min", "Actual R"], horizontal=True, key="rr_mode")
            if mode.startswith("β"):
                rr = st.number_input("β = R / R_min", 1.01, 10.0, _DEFAULT_BETA, 0.05, key="rr_beta")
            else:
                rr = st.number_input("Actual R = L/D", 0.05, 50.0, 2.0, 0.1, key="rr_act")
        with st.expander("5. Column Pressures", expanded=False):
            Pc = st.number_input("Condenser pressure (bar)", 0.1, 20.0, _DEFAULT_P_COND_BAR, 0.05,
                                 format="%.3f", key="Pc")
            Pr = st.number_input("Reboiler pressure (bar)", 0.1, 20.0, _DEFAULT_P_REB_BAR, 0.05,
                                 format="%.3f", key="Pr")
        with st.expander("6. Tray / Stage Height & α", expanded=False):
            th = st.number_input("Stage height (m)", 0.20, 1.50, _DEFAULT_TRAY_HEIGHT_M, 0.05, key="tray_h")
            alpha = st.number_input("Relative volatility α (analytic model)", 1.1, 10.0, 2.2, 0.1,
                                    key="alpha", help="Constant-α model; real EtOH/H2O α falls "
                                                      "from ~10 (dilute) to 1 (azeotrope).")
        with st.expander("7. Condenser Type", expanded=False):
            cond = st.radio("Condenser type", _CONDENSER_OPTIONS, 0, horizontal=True, key="cond_type")

    if st.button("🚀 Run Simulation", key="btn_run", type="primary"):
        errors = []
        if Pr < Pc - 1e-3:
            errors.append("Reboiler pressure must be ≥ condenser pressure.")
        if lk == "Ethanol" and 1 - hk_dist >= _cfg.ETOH_WATER_AZEOTROPE:
            # Warning only: the shortcut method (DWSIM and FUG) uses a relative
            # volatility that does not see the azeotrope, so it still solves.
            st.warning(f"⚠️ x_D,EtOH = {1-hk_dist:.3f} is above the ethanol–water azeotrope "
                       f"({_cfg.ETOH_WATER_AZEOTROPE} at 1 atm). The shortcut method will still "
                       "solve, but a real (rigorous) column cannot reach this purity.")
        kw = dict(F_feed_kmolh=F, T_feed_C=T, P_feed_bar=P, x_eth=x_eth, lk_bot=lk_bot,
                  hk_dist=hk_dist, reflux_value=rr,
                  reflux_mode="beta" if mode.startswith("β") else "actual",
                  P_cond_bar=Pc, P_reb_bar=Pr, tray_height_m=th, condenser_type=cond, alpha=alpha)
        results = None
        if not errors:
            try:
                if dwsim_ok and _DWSIM_IMPORTS_OK:
                    with st.spinner("Running DWSIM…"):
                        try:
                            results = run_dwsim_simulation(lk=lk, hk=hk, **kw)
                            st.success("✅ DWSIM completed.")
                        except ValueError:
                            raise
                        except Exception as exc:  # noqa: BLE001
                            st.warning(f"⚠️ DWSIM failed ({exc}). Using F-U-G fallback.")
                if results is None:
                    results = run_analytic_simulation(**kw)
                    st.info("ℹ️ Analytic F-U-G results.")
            except ValueError as exc:
                errors.append(str(exc))
        for e in errors:
            st.error(f"❌ {e}")
        if results is not None:
            st.session_state["sim_results"] = results

    if "sim_results" not in st.session_state:
        st.info("👆 Set parameters in the sidebar and press **🚀 Run Simulation**.")
        return
    r = st.session_state["sim_results"]
    st.caption("Source: **" + ("🔬 DWSIM (live)" if r["source"] == "dwsim"
                               else "📐 Fenske–Underwood–Gilliland (analytic)") + "**")
    st.subheader("📊 Simulation Results")
    if r["V_strip_kmolh"] <= 0:
        st.warning("⚠️ Stripping vapour V' ≤ 0 (very hot feed): reboiler duty is not meaningful.")

    st.markdown("#### Column Parameters")
    p = st.columns(6)
    p[0].metric("Condenser type", r["condenser_type"])
    p[1].metric("Theoretical stages", f"{r['n_stages']:.0f}")
    p[2].metric("N_min (Fenske)", f"{r['n_min']:.1f}")
    p[3].metric("Feed tray", f"{r['feed_tray']:.0f}")
    p[4].metric("Column height", f"{r['column_height_m']:.1f} m")
    p[5].metric("Stage height", f"{r['tray_height_m']:.2f} m")

    st.markdown("#### Stream Table")
    st.dataframe(pd.DataFrame({
        "Stream": ["Feed", "Distillate", "Bottoms"],
        "Molar Flow (kmol/h)": [r["F_feed_kmolh"], r["F_top_kmolh"], r["F_bot_kmolh"]],
        "Mass Flow (kg/h)": [r["F_feed_kgh"], r["F_top_kgh"], r["F_bot_kgh"]],
        "Temp (°C)": [r["T_feed_C"], r["T_top_C"], r["T_bot_C"]],
        "Pressure (bar)": [r["P_feed_bar"], r["P_cond_bar"], r["P_reb_bar"]],
        "x Ethanol": [r["x_eth_feed"], r["x_eth_top"], r["x_eth_bot"]],
        "x Water": [r["x_wat_feed"], r["x_wat_top"], r["x_wat_bot"]],
    }).round(4), width="stretch")

    st.markdown("#### Equipment Summary")
    eq = {
        "Condenser duty (kW)": f"{r['Q_cond_kw']:.2f}",
        "Reboiler duty (kW)": f"{r['Q_reb_kw']:.2f}",
        "Actual reflux ratio R (L/D)": f"{r['reflux_ratio']:.4f}",
        "Minimum reflux ratio R_min": f"{r['reflux_ratio_min']:.4f}",
        "R / R_min (β)": f"{r['reflux_ratio'] / r['reflux_ratio_min']:.3f}×",
        "N_min — Fenske": f"{r['n_min']:.1f}",
        "Theoretical stages N": f"{r['n_stages']:.0f}",
        "Feed tray (from top)": f"{r['feed_tray']:.0f}",
        "Column height (m)": f"{r['column_height_m']:.1f}",
        "q-parameter": f"{r['q']:.3f}",
        "Feed bubble point at column P (°C)": f"{r['T_bubble_feed_C']:.1f}",
        "Rectifying V / L (kmol/h)": f"{r['V_kmolh']:.1f} / {r['L_kmolh']:.1f}",
        "Ethanol recovery (%)": f"{min(r['ethanol_recovery'], 100):.2f}",
    }
    if r.get("column_diameter_m"):
        eq["Estimated diameter (m)"] = f"{r['column_diameter_m']:.2f}"
    st.dataframe(pd.DataFrame({"Parameter": list(eq), "Value": list(eq.values())}), width="stretch")

    st.markdown("#### Key Metrics")
    m = st.columns(4)
    m[0].metric("Condenser", f"{r['Q_cond_kw']:.1f} kW",
                delta=f"{(r['Q_cond_kw'] / _cfg.Q_COND_BASE - 1) * 100:+.1f}% vs design")
    m[1].metric("Reboiler", f"{r['Q_reb_kw']:.1f} kW",
                delta=f"{(r['Q_reb_kw'] / _cfg.Q_REB_BASE - 1) * 100:+.1f}% vs design")
    m[2].metric("Reflux R", f"{r['reflux_ratio']:.3f}")
    m[3].metric("EtOH recovery", f"{min(r['ethanol_recovery'], 100):.1f}%")

    st.markdown("#### Visualisation")
    fig = plot_summary_bars(
        {"Feed": r["F_feed_kgh"], "Distillate": r["F_top_kgh"], "Bottoms": r["F_bot_kgh"]},
        {"Ethanol": [r["x_eth_feed"], r["x_eth_top"], r["x_eth_bot"]],
         "Water": [r["x_wat_feed"], r["x_wat_top"], r["x_wat_bot"]]},
        ["Feed", "Distillate", "Bottoms"], "Mole Fraction",
        {"Condenser": r["Q_cond_kw"], "Reboiler": r["Q_reb_kw"]}, comp_ylim=(0, 1.1))
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("📐 Analytic Method — Fenske-Underwood-Gilliland-Kirkbride"):
        st.latex(r"D=F\frac{z_{LK}-x_{B,LK}}{x_{D,LK}-x_{B,LK}},\;B=F-D")
        st.latex(r"q=1+\frac{c_{p,L}(T_{bp}(P_{col})-T_F)}{\Delta H_{vap}}")
        st.latex(r"\frac{\alpha z_{LK}}{\alpha-\theta}+\frac{z_{HK}}{1-\theta}=1-q,\quad\theta\in(1,\alpha)")
        st.latex(r"R_{min}+1=\frac{\alpha x_{D,LK}}{\alpha-\theta}+\frac{x_{D,HK}}{1-\theta}")
        st.latex(r"N_{min}=\frac{\ln\left[\frac{x_{D,LK}}{x_{D,HK}}\frac{x_{B,HK}}{x_{B,LK}}\right]}{\ln\alpha}")
        st.latex(r"X=\frac{R-R_{min}}{R+1},\;Y=1-\exp\left[\frac{1+54.4X}{11+117.2X}\frac{X-1}{\sqrt X}\right],\;N=\frac{N_{min}+Y}{1-Y}")
        st.latex(r"\frac{N_R}{N_S}=\left[\frac{z_{HK}}{z_{LK}}\left(\frac{x_{B,LK}}{x_{D,HK}}\right)^2\frac{B}{D}\right]^{0.206}")
        st.latex(r"Q_C=\frac{D(R+1)\Delta H_{vap,D}}{3600},\;Q_R=\frac{[D(R+1)-F(1-q)]\Delta H_{vap,B}}{3600}\;[kW]")


if __name__ == "__main__":
    simulacion_dwsim_page()
