"""
Digital Twin — Bioreactor — DWSIM Interactive Simulation
========================================================
Same idea as the column page: inputs in the sidebar → DWSIM 10 Bioreactor
(``Reactor_BioReactor``) or the analytic Monod-family model (fallback).

Process: continuous (chemostat) or batch anaerobic ethanol fermentation,
glucose → ethanol + CO₂ with Saccharomyces cerevisiae.
"""

from __future__ import annotations

import os
from dataclasses import asdict
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from Body.digital_twin.common import SIM_DIR  # noqa: F401
from Body.digital_twin.common import plot_summary_bars
from Body.digital_twin.bioreactor.bio_model import (BioParams, _derived, operating_curve,
                                                    run_bio_model, simulate_dynamic)
import config as _cfg  # noqa: E402

try:
    from dwsim_interface import DWSIMInterface, DWSIMInterfaceError  # noqa: E402
    from dwsim_data_generator import validate_dwsim_installation  # noqa: E402
    _DWSIM_IMPORTS_OK = True
except Exception as _exc:  # noqa: BLE001
    _DWSIM_IMPORTS_OK = False
    _ERR = str(_exc)

    def validate_dwsim_installation(simulation_file=None):  # type: ignore[misc]
        return False, f"DWSIM modules could not be imported: {_ERR}"


def run_dwsim_bio(p: BioParams) -> dict:
    """Write feed + reactor specs into fermenter.dwxmz, solve, read results."""
    c = _cfg.BIO_COMPOUNDS
    w_glc = p.S_in / p.rho
    w_nh3, w_x = _cfg.BIO_FEED_NH3_FRAC, _cfg.BIO_FEED_X_FRAC
    with DWSIMInterface(_cfg.DWSIM_INSTALL_PATH) as dw:
        dw.load_simulation(_cfg.BIO_SIMULATION_FILE)
        dw.set_stream_temperature(_cfg.BIO_TAG_FEED, p.T_C)
        dw.set_stream_pressure(_cfg.BIO_TAG_FEED, _cfg.BIO_P_BAR)
        dw.set_stream_composition(_cfg.BIO_TAG_FEED, {
            c["water"]: 1 - w_glc - w_nh3 - w_x, c["substrate"]: w_glc,
            c["nsource"]: w_nh3, c["biomass"]: w_x}, basis="mass")
        dw.set_stream_mass_flow(_cfg.BIO_TAG_FEED, p.feed_kgh)
        dw.set_bioreactor_parameters(
            _cfg.BIO_TAG_REACTOR,
            mode="Continuous" if p.mode == "Continuous" else "Batch",
            kinetic_model=p.kinetic_model, thermal_mode="Isothermal", aerobic=False,
            volume_m3=p.volume_m3, batch_duration_s=p.batch_h * 3600.0,
            mu_max_h=p.mu_max, ks_gL=p.Ks,
            ki_gL=p.Ki if p.kinetic_model == "Haldane" else None,
            moser_n=p.n if p.kinetic_model == "Moser" else None,
            yxs=p.Yxs, yps=p.Yps, ms=p.ms, kd_h=p.kd,
            biomass=c["biomass"], substrate=c["substrate"], product=c["product"],
            co2=c["co2"], nsource=c["nsource"], water=c["water"])
        dw.run_simulation()
        res = dw.get_bioreactor_results(_cfg.BIO_TAG_REACTOR)
        f = dw.get_stream_property(_cfg.BIO_TAG_FEED, "MassFlow") * 3600
        br = dw.get_stream_property(_cfg.BIO_TAG_BROTH, "MassFlow") * 3600
        try:
            gas = dw.get_stream_property(_cfg.BIO_TAG_OFFGAS, "MassFlow") * 3600
        except DWSIMInterfaceError:
            gas = max(f - br, 0.0)

        # Component mass flows (kg/h) straight from DWSIM's streams — no
        # density assumption (the broth is ~995 kg/m3, not 1000).
        def cmf(tag, comp):
            try:
                return dw.get_stream_property(tag, "CompoundMassFlow", comp) * 3600
            except DWSIMInterfaceError:
                return None
        flows = {
            "etoh": cmf(_cfg.BIO_TAG_BROTH, c["product"]),
            "glc_out": cmf(_cfg.BIO_TAG_BROTH, c["substrate"]),
            "x_out": cmf(_cfg.BIO_TAG_BROTH, c["biomass"]),
            "glc_in": cmf(_cfg.BIO_TAG_FEED, c["substrate"]),
            "x_in": cmf(_cfg.BIO_TAG_FEED, c["biomass"]),
        }

    S, X, P = res["S_gL"] or 0.0, res["X_gL"] or 0.0, res["P_gL"] or 0.0
    Q = f / p.rho if p.mode == "Continuous" else p.volume_m3 / p.batch_h
    out = _derived(p, Q, S, X, P, res["mu_h"] or 0.0)
    out.update({"source": "dwsim", "washout": X < 1e-6, "F_feed_kgh": f, "F_broth_kgh": br,
                "F_gas_kgh": gas, "dwsim_results": res, "params": asdict(p)})
    if all(v is not None for v in flows.values()):
        etoh, glc_in, glc_out = flows["etoh"], flows["glc_in"], flows["glc_out"]
        used = glc_in - glc_out
        out.update({
            "etoh_kgh": etoh, "glc_in_kgh": glc_in, "glc_out_kgh": glc_out,
            "x_kgh": flows["x_out"] - flows["x_in"],                 # net biomass produced
            "conversion_pct": used / glc_in * 100 if glc_in > 0 else 0.0,
            "yield_ps": etoh / used if used > 1e-9 else 0.0,
            "yield_theor_pct": etoh / used / 0.511 * 100 if used > 1e-9 else 0.0,
            "productivity_gLh": etoh / p.volume_m3,                   # kg/m3/h = g/L/h
            "Q_ferm_kW": etoh / 0.09214 * abs(p.dH_kJmol) / 3600.0,
        })
    if res.get("Q_duty_kW"):
        out["Q_ferm_kW"] = abs(res["Q_duty_kW"])
    return out


def simulacion_bioreactor_page():
    st.header("🧫 DWSIM Interactive Simulation — Bioreactor")
    st.markdown("Anaerobic ethanol fermentation (*S. cerevisiae*, glucose → ethanol + CO₂). "
                "DWSIM 10 **Bioreactor** is used when available; otherwise the analytic "
                "Monod-family chemostat/batch model runs as fallback.")
    ok, msg = validate_dwsim_installation(_cfg.BIO_SIMULATION_FILE)
    (st.success if ok else st.warning)(
        f"{'✅ DWSIM available' if ok else '⚠️ DWSIM not available (analytic fallback)'} — {msg}")
    st.markdown("---")
    st.subheader("Design Reference")
    st.caption(f"Flowsheet: `{os.path.basename(_cfg.BIO_SIMULATION_FILE)}` | Reactor "
               f"**{_cfg.BIO_TAG_REACTOR}** | Feed `{_cfg.BIO_TAG_FEED}` | Broth "
               f"`{_cfg.BIO_TAG_BROTH}` | Off-gas `{_cfg.BIO_TAG_OFFGAS}`")
    c = st.columns(4)
    c[0].metric("Working volume", f"{_cfg.BIO_VOLUME_M3:.0f} m³")
    c[1].metric("Base feed", f"{_cfg.BIO_FEED_BASE:,.0f} kg/h")
    c[2].metric("Glucose in feed", f"{_cfg.BIO_S_FEED:.0f} g/L")
    c[3].metric("Design Y_P/S", f"{_cfg.BIO_YPS:.2f} g/g")
    st.markdown("---")

    with st.sidebar:
        st.header("🔧 Bioreactor Inputs")
        with st.expander("1. Feed (must)", expanded=True):
            feed = st.number_input("Mass flow (kg/h)", 10.0, 100000.0, float(_cfg.BIO_FEED_BASE), 50.0, key="b_feed")
            s_in = st.number_input("Glucose in feed S_in (g/L)", 1.0, 300.0, float(_cfg.BIO_S_FEED), 5.0, key="b_sin")
            T = st.number_input("Temperature (°C)", 20.0, 40.0, float(_cfg.BIO_T_C), 0.5, key="b_T")
        with st.expander("2. Reactor", expanded=True):
            mode = st.radio("Operating mode", ["Continuous", "Batch"], horizontal=True, key="b_mode")
            V = st.number_input("Working volume (m³)", 0.01, 5000.0, float(_cfg.BIO_VOLUME_M3), 1.0, key="b_V")
            tb = st.number_input("Batch duration (h)", 1.0, 240.0, 24.0, 1.0, key="b_tb",
                                 disabled=mode != "Batch")
        with st.expander("3. Kinetics", expanded=True):
            km = st.selectbox("Kinetic model", ["Monod", "Haldane", "Moser", "Contois"], key="b_km")
            mu_max = st.number_input("μ_max (1/h)", 0.01, 2.0, float(_cfg.BIO_MU_MAX), 0.01, key="b_mu")
            ks = st.number_input("K_s (g/L)" if km != "Contois" else "K_s (g S/g X)",
                                 0.001, 50.0, float(_cfg.BIO_KS), 0.05, key="b_ks")
            ki = st.number_input("K_i (g/L) — Haldane", 1.0, 1000.0, float(_cfg.BIO_KI), 5.0,
                                 key="b_ki", disabled=km != "Haldane")
            n = st.number_input("Moser exponent n", 0.2, 5.0, 1.0, 0.1, key="b_n", disabled=km != "Moser")
        with st.expander("4. Yields, maintenance, death", expanded=False):
            yxs = st.number_input("Y_X/S (g/g)", 0.01, 0.6, float(_cfg.BIO_YXS), 0.01, key="b_yxs")
            yps = st.number_input("Y_P/S (g/g)", 0.0, 0.511, float(_cfg.BIO_YPS), 0.01, key="b_yps",
                                  help="Theoretical max for ethanol: 0.511 g/g (Gay-Lussac).")
            ms = st.number_input("m_s (g/g/h)", 0.0, 1.0, float(_cfg.BIO_MS), 0.01, key="b_ms")
            kd = st.number_input("k_d (1/h)", 0.0, 0.2, float(_cfg.BIO_KD), 0.005, key="b_kd")

    p = BioParams(feed_kgh=feed, S_in=s_in, rho=_cfg.BIO_RHO, volume_m3=V, T_C=T, mode=mode,
                  batch_h=tb, kinetic_model=km, mu_max=mu_max, Ks=ks, Ki=ki, n=n, Yxs=yxs,
                  Yps=yps, ms=ms, kd=kd, dH_kJmol=_cfg.BIO_DH_FERM)

    if st.button("🚀 Run Simulation", key="b_run", type="primary"):
        res = None
        if ok and _DWSIM_IMPORTS_OK:
            with st.spinner("Running DWSIM Bioreactor…"):
                try:
                    res = run_dwsim_bio(p)
                    st.success("✅ DWSIM completed.")
                except Exception as exc:  # noqa: BLE001
                    st.warning(f"⚠️ DWSIM failed ({exc}). Using analytic model.")
        if res is None:
            res = run_bio_model(p)
            st.info("ℹ️ Analytic Monod-family results.")
        st.session_state["bio_sim"] = res

    if "bio_sim" not in st.session_state:
        st.info("👆 Set parameters in the sidebar and press **🚀 Run Simulation**.")
        return
    r = st.session_state["bio_sim"]
    pr = BioParams(**r["params"])
    st.caption("Source: **" + ("🔬 DWSIM (live)" if r["source"] == "dwsim" else "📐 Analytic model") + "**")
    if r.get("washout"):
        st.error("☠️ **Washout**: D + k_d ≥ μ(S_in). Cells are flushed out — lower the feed "
                 "flow or increase the volume.")
    if not r.get("carbon_balance_ok", True):
        st.warning("⚠️ Carbon balance infeasible (Y_P/S + Y_X/S too high): CO₂ clipped to 0.")
    if pr.mode == "Batch" and abs(r.get("Q_eff_vs_feed_pct", 0)) > 5:
        st.warning(f"Batch: V/t_b differs from the feed by {r['Q_eff_vs_feed_pct']:+.0f} % "
                   "(DWSIM warns above 5 %).")

    st.subheader("📊 Simulation Results")
    m = st.columns(6)
    m[0].metric("Dilution rate D", f"{r['D_h']:.4f} 1/h")
    m[1].metric("Residence time τ", f"{r['tau_h']:.1f} h")
    m[2].metric("μ", f"{r['mu_h']:.4f} 1/h")
    m[3].metric("Glucose conversion", f"{r['conversion_pct']:.2f} %")
    m[4].metric("Y_P/S", f"{r['yield_ps']:.3f} g/g", help=f"{r['yield_theor_pct']:.1f} % of theoretical")
    m[5].metric("Productivity", f"{r['productivity_gLh']:.2f} g/L/h")

    st.markdown("#### Stream Table")
    st.dataframe(pd.DataFrame({
        "Stream": ["Feed (must)", "Broth (beer)", "Off-gas"],
        "Mass Flow (kg/h)": [r["F_feed_kgh"], r["F_broth_kgh"], r["F_gas_kgh"]],
        "Glucose (g/L)": [pr.S_in, r["S_gL"], 0.0],
        "Ethanol (g/L)": [0.0, r["P_gL"], 0.0],
        "Biomass (g/L)": [0.0, r["X_gL"], 0.0],
        "Temp (°C)": [pr.T_C, pr.T_C, pr.T_C],
    }).round(3), width="stretch")
    st.markdown("#### Reactor Summary")
    eq = {"Ethanol produced (kg/h)": r["etoh_kgh"], "Glucose fed / left (kg/h)":
          f"{r['glc_in_kgh']:.1f} / {r['glc_out_kgh']:.2f}", "Biomass produced, net (kg/h)": r["x_kgh"],
          "CO₂ to off-gas (kg/h)": r["F_gas_kgh"], "Fermentation heat to remove (kW)": r["Q_ferm_kW"],
          "Kinetic model": pr.kinetic_model, "Operating mode": pr.mode}
    if r["source"] == "dwsim":
        eq.update({f"DWSIM {k}": v for k, v in r["dwsim_results"].items() if v is not None})
    st.dataframe(pd.DataFrame({"Parameter": list(eq), "Value": [
        f"{v:.3f}" if isinstance(v, float) else str(v) for v in eq.values()]}), width="stretch")

    st.markdown("#### Visualisation")
    fig = plot_summary_bars(
        {"Feed": r["F_feed_kgh"], "Broth": r["F_broth_kgh"], "Off-gas": r["F_gas_kgh"]},
        {"Glucose": [pr.S_in, r["S_gL"]], "Ethanol": [0.0, r["P_gL"]], "Biomass": [0.0, r["X_gL"]]},
        ["Feed", "Broth"], "Concentration (g/L)", {"Cooling": r["Q_ferm_kW"]})
    st.pyplot(fig)
    plt.close(fig)

    c1, c2 = st.columns(2)
    with c1:
        t_end = pr.batch_h if pr.mode == "Batch" else min(max(8 * r["tau_h"], 24), 600)
        traj = simulate_dynamic(pr, t_end, continuous=pr.mode == "Continuous")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(traj.t_h, traj.S_gL, label="Glucose S", color="#C44E52")
        ax.plot(traj.t_h, traj.P_gL, label="Ethanol P", color="#55A868")
        ax.plot(traj.t_h, traj.X_gL * 5, label="Biomass X ×5", color="#4C72B0")
        ax.set_xlabel("Time (h)"); ax.set_ylabel("g/L"); ax.grid(True, ls="--", alpha=.5)
        ax.set_title("Batch profile" if pr.mode == "Batch" else "Start-up trajectory (analytic)")
        ax.legend(fontsize=8); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    with c2:
        oc = operating_curve(pr)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(oc.D_h, oc.P_gL, label="Ethanol P (g/L)", color="#55A868")
        ax.plot(oc.D_h, oc.S_gL, label="Glucose S (g/L)", color="#C44E52")
        ax2 = ax.twinx()
        ax2.plot(oc.D_h, oc.productivity_gLh, ls="--", color="#8172B2", label="Productivity")
        ax2.set_ylabel("Productivity (g/L/h)")
        if pr.mode == "Continuous":
            ax.axvline(r["D_h"], color="k", ls=":", label="Operating D")
        ax.set_xlabel("Dilution rate D (1/h)"); ax.set_ylabel("g/L")
        ax.set_title("Chemostat operating curve"); ax.grid(True, ls="--", alpha=.5)
        ax.legend(loc="center left", fontsize=8); fig.tight_layout(); st.pyplot(fig); plt.close(fig)

    with st.expander("📐 Model equations"):
        st.latex(r"\frac{dX}{dt}=\mu X-k_dX-DX,\quad\frac{dS}{dt}=-\frac{\mu X}{Y_{X/S}}-m_sX+D(S_{in}-S),\quad\frac{dP}{dt}=\frac{Y_{P/S}}{Y_{X/S}}\mu X-DP")
        st.latex(r"\text{Monod: }\mu=\frac{\mu_{max}S}{K_s+S}\quad\text{Haldane: }\mu=\frac{\mu_{max}S}{K_s+S+S^2/K_i}\quad\text{Contois: }\mu=\frac{\mu_{max}S}{K_sX+S}")
        st.latex(r"\text{Steady state: }\mu=D+k_d,\;X=\frac{D(S_{in}-S)}{\mu/Y_{X/S}+m_s},\;P=\frac{Y_{P/S}\,\mu X}{Y_{X/S}D}")
        st.latex(r"0.400\,\Delta S=0.521\,P+0.488\,X+0.273\,\text{CO}_2\quad(\text{carbon balance})")
        st.latex(r"\dot Q_{ferm}=\frac{P\,Q}{92.14}\,|\Delta H_r|,\;\Delta H_r\approx-69\;\text{kJ/mol glucose}")