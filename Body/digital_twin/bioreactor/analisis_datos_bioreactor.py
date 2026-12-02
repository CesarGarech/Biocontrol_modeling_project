"""
Digital Twin — Bioreactor — SCADA Data Generation & Analysis

Same 3-step pipeline as the column.

Sensors (hourly): F_feed, F_broth, F_gas (kg/h) · S glucose, P ethanol,
X biomass (g/L) · T broth (°C) · Q_cool cooling duty (kW).

Balance reconciled:  F_feed − F_broth − F_gas = 0
KPIs:
* Yield adherence      Y_P/S = P·F_broth / (S_in·F_feed − S·F_broth) vs design
* Stoichiometric closure  ethanol produced / CO₂ off-gas vs design ratio
  (detects CO₂ meter drift, contamination or by-products such as glycerol)
* Glucose conversion   1 − S·F_broth / (S_in·F_feed)
* Mass balance error   (generic)
"""
from dataclasses import replace

import numpy as np
import pandas as pd

from Body.digital_twin.common import SIM_DIR  # noqa: F401
from Body.digital_twin.common import KPISpec, ProcessSpec, SignalSpec, render_scada_page
from Body.digital_twin.bioreactor.bio_model import BioParams, chemostat_steady_state
import config as _cfg  # noqa: E402

try:
    from dwsim_data_generator import generate_dwsim_bio_data, validate_dwsim_installation
    _GEN_OK = True
except Exception as _exc:  # noqa: BLE001
    _GEN_OK, _GEN_ERR = False, str(_exc)

_EPS = 1e-9

DESIGN = BioParams(feed_kgh=_cfg.BIO_FEED_BASE, S_in=_cfg.BIO_S_FEED, rho=_cfg.BIO_RHO,
                   volume_m3=_cfg.BIO_VOLUME_M3, T_C=_cfg.BIO_T_C, mu_max=_cfg.BIO_MU_MAX,
                   Ks=_cfg.BIO_KS, Ki=_cfg.BIO_KI, Yxs=_cfg.BIO_YXS, Yps=_cfg.BIO_YPS,
                   ms=_cfg.BIO_MS, kd=_cfg.BIO_KD, dH_kJmol=_cfg.BIO_DH_FERM)
_DES = chemostat_steady_state(DESIGN)
# Design references computed with the SAME formulas compute_kpis() applies to
# plant data (ethanol measured in the broth × broth flow), so an exact design
# operation gives 100 % adherence.
_ETOH_DES_KGH = _DES["P_gL"] * _DES["F_broth_kgh"] / _cfg.BIO_RHO
DESIGN_YIELD = (_DES["P_gL"] * _DES["F_broth_kgh"]
                / (_cfg.BIO_S_FEED * _DES["F_feed_kgh"] - _DES["S_gL"] * _DES["F_broth_kgh"]))
DESIGN_ETOH_CO2 = _ETOH_DES_KGH / max(_DES["F_gas_kgh"], _EPS)

SIGNALS = [
    SignalSpec("F_feed", "Feed (must) Flow", "kg/h", "gray", "left", _cfg.BIO_SIGMA_FEED, 1, 500, 5),
    SignalSpec("F_broth", "Broth (beer) Flow", "kg/h", "tab:blue", "left", _cfg.BIO_SIGMA_BROTH, 1, 500, 5),
    SignalSpec("F_gas", "Off-gas CO₂ Flow", "kg/h", "tab:orange", "left", _cfg.BIO_SIGMA_GAS, 0.1, 100, 0.5),
    SignalSpec("T", "Broth Temperature", "°C", "tab:brown", "left", _cfg.BIO_SIGMA_T, 0.01, 5, 0.05),
    SignalSpec("S", "Residual Glucose S", "g/L", "tab:red", "right", _cfg.BIO_SIGMA_S, 0.001, 5, 0.01),
    SignalSpec("P", "Ethanol P", "g/L", "tab:green", "right", _cfg.BIO_SIGMA_P, 0.01, 10, 0.1),
    SignalSpec("X", "Biomass X", "g/L", "tab:purple", "right", _cfg.BIO_SIGMA_X, 0.01, 5, 0.05),
    SignalSpec("Q_cool", "Cooling Duty", "kW", "tab:cyan", "right", _cfg.BIO_SIGMA_Q, 0.1, 50, 0.5),
]


def true_profile(n_points: int) -> pd.DataFrame:
    """Quasi-steady chemostat response to a sinusoidal feed disturbance."""
    feed = _cfg.BIO_FEED_BASE + np.sin(np.linspace(0, np.pi, n_points)) * _cfg.BIO_PERTURBATION_AMPLITUDE
    rows = [chemostat_steady_state(replace(DESIGN, feed_kgh=float(f))) for f in feed]
    return pd.DataFrame(rows)


def generate_synthetic(n_points: int, sigmas: dict, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tp = true_profile(n_points)
    return pd.DataFrame({
        "Timestamp": pd.date_range("2026-01-01 08:00", periods=n_points, freq="h"),
        "F_feed_raw": rng.normal(tp.F_feed_kgh, sigmas["F_feed"]),
        "F_broth_raw": rng.normal(tp.F_broth_kgh, sigmas["F_broth"]),
        "F_gas_raw": rng.normal(tp.F_gas_kgh, sigmas["F_gas"]),
        "T_raw": rng.normal(_cfg.BIO_T_C, sigmas["T"], n_points),
        "S_raw": np.abs(rng.normal(tp.S_gL, sigmas["S"])),
        "P_raw": rng.normal(tp.P_gL, sigmas["P"]),
        "X_raw": rng.normal(tp.X_gL, sigmas["X"]),
        "Q_cool_raw": rng.normal(tp.Q_ferm_kW, sigmas["Q_cool"]),
    })


def _dwsim_generate(n_points: int, sigmas: dict, seed: int) -> pd.DataFrame:
    pert = np.sin(np.linspace(0, np.pi, n_points)) * _cfg.BIO_PERTURBATION_AMPLITUDE
    return generate_dwsim_bio_data(n_points, perturbations=pert, sigmas=sigmas, seed=seed)


def _dwsim_validate():
    if not _GEN_OK:
        return False, f"DWSIM modules could not be imported: {_GEN_ERR}"
    return validate_dwsim_installation(_cfg.BIO_SIMULATION_FILE)


def compute_kpis(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    S, P = out["S_filtered"].clip(lower=0), out["P_filtered"]
    Fi, Fb, Fg = out["F_feed_rec"], out["F_broth_rec"], out["F_gas_rec"]
    glc_used = _cfg.BIO_S_FEED * Fi - S * Fb                     # (g/L)(kg/h) — ρ cancels
    out["Yield_PS"] = P * Fb / (glc_used + _EPS)
    out["KPI_Yield_%"] = 100 - (out["Yield_PS"] - DESIGN_YIELD).abs() / DESIGN_YIELD * 100
    ratio = (P * Fb / _cfg.BIO_RHO) / (Fg + _EPS)
    out["EtOH_CO2_ratio"] = ratio
    out["KPI_Stoich_%"] = 100 - (ratio - DESIGN_ETOH_CO2).abs() / DESIGN_ETOH_CO2 * 100
    out["KPI_Conversion_%"] = 100 * (1 - S * Fb / (_cfg.BIO_S_FEED * Fi + _EPS))
    out["Productivity_gLh"] = P * (Fi / _cfg.BIO_RHO) / _cfg.BIO_VOLUME_M3
    return out


SPEC = ProcessSpec(
    key="bio",
    header="📡 SCADA Data Generation & Analysis — Bioreactor",
    title=f"Fermentation Bioreactor {_cfg.BIO_TAG_REACTOR}",
    signals=SIGNALS,
    rec_bases=["F_feed", "F_broth", "F_gas"],
    A=np.array([[1.0, -1.0, -1.0]]),
    ref_base="F_feed",
    synthetic=generate_synthetic,
    dwsim_generate=_dwsim_generate,
    dwsim_validate=_dwsim_validate,
    compute_kpis=compute_kpis,
    kpis=[
        KPISpec("KPI_Yield_%", "Yield Adherence", _cfg.BIO_TARGET_YIELD_ADH, 50.0, 99.0,
                color="green", plot_title=f"KPI: Ethanol Yield Adherence (design Y_P/S = {DESIGN_YIELD:.3f} g/g, broth basis)"),
        KPISpec("KPI_Stoich_%", "Stoichiometric Closure", 85.0, 50.0, 99.0, color="teal",
                plot_title=f"KPI: Ethanol / CO₂ Closure (design ratio {DESIGN_ETOH_CO2:.2f} kg/kg)",
                plot_ylabel="Closure (%)"),
        KPISpec("KPI_Conversion_%", "Glucose Conversion", _cfg.BIO_TARGET_CONVERSION, 50.0, 99.9,
                0.1, color="crimson", plot_title="KPI: Glucose Conversion", plot_ylabel="Conversion (%)"),
    ],
    treatment_base="F_feed",
    default_outliers="12, 22, 30, 48, 55, 67, 75, 85, 92",
    default_mass_threshold=2.0,
    default_window=_cfg.WINDOW_SIZE,
    default_points=_cfg.N_POINTS,
    default_seed=_cfg.SEED,
    kpi_help_md=(
        f"- *Yield Adherence* — Y_P/S from reconciled flows vs design {DESIGN_YIELD:.3f} g/g "
        "(ethanol in the broth stream; theoretical max 0.511).\n"
        "- *Stoichiometric Closure* — ethanol produced per kg of CO₂ vs design; a drop points to a "
        "CO₂-meter drift, contamination or by-products (glycerol, acetate).\n"
        "- *Glucose Conversion* — fraction of fed glucose consumed (washout → conversion collapses)."
    ),
    table_cols=["Timestamp", "F_feed_rec", "F_broth_rec", "F_gas_rec", "S_filtered", "P_filtered",
                "X_filtered", "T_filtered", "Q_cool_filtered", "Error_Mass_Before_%",
                "GlobalTest_chi2", "Yield_PS", "EtOH_CO2_ratio", "Productivity_gLh",
                "KPI_Yield_%", "KPI_Stoich_%", "KPI_Conversion_%"],
    csv_name="digital_twin_bioreactor_results.csv",
)


def analisis_datos_bioreactor_page():
    render_scada_page(SPEC)


if __name__ == "__main__":
    analisis_datos_bioreactor_page()