"""
Digital Twin — Distillation column — SCADA Data Generation & Analysis
=====================================================================
Thin wrapper: describes the column (signals, balance A·x = 0, KPIs) and hands
it to the shared 3-step pipeline in ``common (scada_page)``.

Balance reconciled:  F_feed − F_top − F_bottom = 0
KPIs: Separation adherence (distillate split) · Energy ratio adherence
      (Q_cond/Q_reb) · Mass balance error (generic).
"""
import numpy as np
import pandas as pd

from Body.digital_twin.common import SIM_DIR  
from Body.digital_twin.common import KPISpec, ProcessSpec, SignalSpec, render_scada_page
import config as _cfg 

try:
    from dwsim_data_generator import generate_dwsim_data, validate_dwsim_installation
    _GEN_OK = True
except Exception as _exc:  # noqa: BLE001  (pythonnet missing, etc.)
    _GEN_OK, _GEN_ERR = False, str(_exc)

_EPS = 1e-9
_DESIGN_ENERGY_RATIO = _cfg.Q_COND_BASE / _cfg.Q_REB_BASE

SIGNALS = [
    SignalSpec("F_feed", "Feed Flow", "kg/h", "gray", "left", _cfg.SIGMA_FEED, 10, 1000, 10),
    SignalSpec("F_top", "Top (Distillate) Flow", "kg/h", "tab:blue", "left", _cfg.SIGMA_TOP, 10, 500, 10),
    SignalSpec("F_bottom", "Bottom Flow", "kg/h", "tab:orange", "left", _cfg.SIGMA_BOTTOM, 10, 500, 10),
    SignalSpec("Q_cond", "Condenser Duty (Q_cond)", "kW", "tab:cyan", "right", _cfg.SIGMA_Q_COND, 1, 200, 5),
    SignalSpec("Q_reb", "Reboiler Duty (Q_reb)", "kW", "tab:red", "right", _cfg.SIGMA_Q_REB, 1, 200, 5),
]


def generate_synthetic(n_points: int, sigmas: dict, seed: int) -> pd.DataFrame:
    """Gaussian-noise SCADA readings around the design point (sinusoidal feed)."""
    rng = np.random.default_rng(seed)
    feed = _cfg.FLOW_FEED_BASE + np.sin(np.linspace(0, np.pi, n_points)) * _cfg.PERTURBATION_AMPLITUDE
    scale = feed / _cfg.FLOW_FEED_BASE      # duties follow the feed (as DWSIM does)
    return pd.DataFrame({
        "Timestamp": pd.date_range("2026-01-01 08:00", periods=n_points, freq="h"),
        "F_feed_raw": rng.normal(feed, sigmas["F_feed"]),
        "F_top_raw": rng.normal(feed * _cfg.SPLIT_TOP, sigmas["F_top"]),
        "F_bottom_raw": rng.normal(feed * _cfg.SPLIT_BOTTOM, sigmas["F_bottom"]),
        "Q_cond_raw": rng.normal(_cfg.Q_COND_BASE * scale, sigmas["Q_cond"]),
        "Q_reb_raw": rng.normal(_cfg.Q_REB_BASE * scale, sigmas["Q_reb"]),
    })


def _dwsim_generate(n_points: int, sigmas: dict, seed: int) -> pd.DataFrame:
    pert = np.sin(np.linspace(0, np.pi, n_points)) * _cfg.PERTURBATION_AMPLITUDE
    return generate_dwsim_data(n_points, perturbations=pert, sigmas=sigmas, seed=seed)


def _dwsim_validate():
    if not _GEN_OK:
        return False, f"DWSIM modules could not be imported: {_GEN_ERR}"
    return validate_dwsim_installation(_cfg.SIMULATION_FILE)


def compute_kpis(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    split = out["F_top_rec"] / (out["F_feed_rec"] + _EPS)
    out["KPI_Separation_%"] = 100.0 - (split - _cfg.SPLIT_TOP).abs() / _cfg.SPLIT_TOP * 100.0
    ratio = out["Q_cond_filtered"] / (out["Q_reb_filtered"] + _EPS)
    out["KPI_Energy_%"] = 100.0 - (ratio - _DESIGN_ENERGY_RATIO).abs() / _DESIGN_ENERGY_RATIO * 100.0
    return out


SPEC = ProcessSpec(
    key="da",
    header="📡 SCADA Data Generation & Analysis — Distillation Column",
    title=f"Ethanol Distillation Column {_cfg.TAG_COLUMN}",
    signals=SIGNALS,
    rec_bases=["F_feed", "F_top", "F_bottom"],
    A=np.array([[1.0, -1.0, -1.0]]),
    ref_base="F_feed",
    synthetic=generate_synthetic,
    dwsim_generate=_dwsim_generate,
    dwsim_validate=_dwsim_validate,
    compute_kpis=compute_kpis,
    kpis=[
        KPISpec("KPI_Separation_%", "Separation Adherence", 90.0, 70.0, 99.0, color="purple",
                plot_title=f"KPI: Adherence to Target Distillate Split ({_cfg.SPLIT_TOP*100:.0f} %)"),
        KPISpec("KPI_Energy_%", "Energy Efficiency", 85.0, 70.0, 99.0, color="teal",
                plot_title="KPI: Energy Ratio Adherence (Q_cond / Q_reb)",
                plot_ylabel="Efficiency (%)"),
    ],
    treatment_base="F_feed",
    default_mass_threshold=_cfg.MAX_MASS_BALANCE_ERROR,
    default_window=_cfg.WINDOW_SIZE,
    default_points=_cfg.N_POINTS,
    default_seed=_cfg.SEED,
    kpi_help_md=(
        f"- *Separation Adherence* — closeness of the reconciled distillate split to the design "
        f"({_cfg.SPLIT_TOP*100:.0f} % of feed). 100 % = perfect.\n"
        "- *Energy Efficiency* — closeness of Q_cond/Q_reb to the design ratio."
    ),
    table_cols=["Timestamp", "F_feed_rec", "F_top_rec", "F_bottom_rec", "Q_cond_filtered",
                "Q_reb_filtered", "Error_Mass_Before_%", "GlobalTest_chi2",
                "KPI_Separation_%", "KPI_Energy_%"],
    csv_name="digital_twin_column_results.csv",
)


def analisis_datos_page():
    render_scada_page(SPEC)


if __name__ == "__main__":
    analisis_datos_page()