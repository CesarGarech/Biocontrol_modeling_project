"""
Digital Twin — Shared code (distillation column and bioreactor)

Everything the Digital Twins have in common in a single file:

  1. PATHS            — adds Simulation/ to the path (config, dwsim_interface)
  2. SIGNALS          — IQR, outlier injection, interpolation + moving average
  3. RECONCILIATION   — WLS with constraints A·x = 0 (closed form) + χ² test
  4. PLOTS            — raw signals, dashboard, summary bars
  5. SCADA PAGE       — generic 3-step page + KPI cards with traffic lights
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from scipy.stats import chi2  # noqa: E402


# 1. RUTAS

SIM_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "Simulation"))
if SIM_DIR not in sys.path:
    sys.path.insert(0, SIM_DIR)




# 2. SEÑALES — convención: <base>_raw, <base>_raw_outlier, <base>_filtered

def iqr_mask(series: pd.Series, k: float = 1.5) -> pd.Series:
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return (series < q1 - k * iqr) | (series > q3 + k * iqr)


def add_iqr_flags(df: pd.DataFrame, bases: Iterable[str], k: float = 1.5) -> pd.DataFrame:
    """Copy of *df* with boolean ``<base>_raw_outlier`` columns (no replacement)."""
    out = df.copy()
    for b in bases:
        out[f"{b}_raw_outlier"] = iqr_mask(out[f"{b}_raw"], k)
    return out


def inject_outliers(df: pd.DataFrame, indices: Sequence[int], bases: Sequence[str],
                    seed: int, factors: Sequence[float] = (1.8, 0.3)) -> pd.DataFrame:
    """Multiply one random signal per index by a spike/drop factor."""
    rng = np.random.default_rng(seed + 99)
    out = df.copy()
    cols = [f"{b}_raw" for b in bases]
    for idx in indices:
        if 0 <= idx < len(out):
            col = str(rng.choice(cols))
            out.loc[idx, col] = out.loc[idx, col] * float(rng.choice(list(factors)))
    return out


def clean_and_filter(df: pd.DataFrame, bases: Sequence[str], window: int,
                     k: float = 1.5) -> pd.DataFrame:
    """IQR flag -> NaN -> linear interpolation -> centred moving average.

    The raw columns keep the ORIGINAL readings (outliers included) so plots can
    show them; the cleaned signal only feeds the ``_filtered`` column.  Rows at
    the edges without a full MA window are dropped.
    """
    out = df.copy()
    for b in bases:
        raw = out[f"{b}_raw"]
        mask = iqr_mask(raw, k)
        out[f"{b}_raw_outlier"] = mask
        clean = raw.mask(mask).interpolate(method="linear", limit_direction="both")
        out[f"{b}_filtered"] = clean.rolling(window=window, center=True).mean()
    filt_cols = [f"{b}_filtered" for b in bases]
    return out.dropna(subset=filt_cols).reset_index(drop=True)


def parse_indices(text: str) -> list[int]:
    """'10, 25,40' -> [10, 25, 40]   (raises ValueError on bad input)."""
    return [int(x.strip()) for x in (text or "").split(",") if x.strip()]



# 3. RECONCILIACION WLS — x̂ = y − ΣAᵀ(AΣAᵀ)⁻¹Ay ;  γ = rᵀ(AΣAᵀ)⁻¹r ~ χ²(k)

_EPS = 1e-9


def wls_reconcile(Y: np.ndarray, sigmas: Sequence[float], A: np.ndarray):
    """Y: (n, m) measurements, sigmas: (m,), A: (k, m).  -> (X̂, γ)."""
    Y = np.atleast_2d(np.asarray(Y, float))
    A = np.atleast_2d(np.asarray(A, float))
    S = np.diag(np.asarray(sigmas, float) ** 2)
    M = A @ S @ A.T                       # (k, k)
    Minv = np.linalg.inv(M)
    R = Y @ A.T                           # (n, k) residuals of the constraints
    X = Y - R @ Minv.T @ (S @ A.T).T      # (n, m)
    gamma = np.einsum("ij,jk,ik->i", R, Minv, R)
    return X, gamma


def reconcile_df(df: pd.DataFrame, bases: Sequence[str], sigmas: Sequence[float],
                 A: np.ndarray, ref_base: str, alpha: float = 0.05) -> pd.DataFrame:
    """Adds ``<base>_rec``, ``Error_Mass_Before_%`` (|A y| / ref · 100, first
    constraint), ``GlobalTest_chi2`` and ``GrossError`` (bool) columns."""
    out = df.reset_index(drop=True).copy()
    Y = out[[f"{b}_filtered" for b in bases]].to_numpy()
    X, gamma = wls_reconcile(Y, sigmas, A)
    for j, b in enumerate(bases):
        out[f"{b}_rec"] = X[:, j]
    A = np.atleast_2d(A)
    ref = out[f"{ref_base}_filtered"].to_numpy()
    out["Error_Mass_Before_%"] = np.abs(Y @ A[0]) / (np.abs(ref) + _EPS) * 100.0
    out["GlobalTest_chi2"] = gamma
    out["GrossError"] = gamma > chi2.ppf(1 - alpha, df=A.shape[0])
    return out



# 4. GRAFICAS 

def plot_raw_signals(df: pd.DataFrame, signals: Sequence, title: str) -> plt.Figure:
    """Grid of raw signals: ``side='left'`` signals in column 0, ``'right'`` in
    column 1.  Red dots mark IQR outliers when ``<base>_raw_outlier`` exists."""
    left = [s for s in signals if s.side == "left"]
    right = [s for s in signals if s.side != "left"]
    nrows = max(len(left), len(right), 1)
    fig, axs = plt.subplots(nrows, 2, figsize=(16, 3.3 * nrows), sharex=True, squeeze=False)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    for c, group in enumerate((left, right)):
        for r in range(nrows):
            ax = axs[r, c]
            if r >= len(group):
                ax.axis("off")
                continue
            s = group[r]
            col = f"{s.base}_raw"
            ax.plot(df["Timestamp"], df[col], color=s.color, alpha=0.7, label="Raw Signal")
            oc = f"{col}_outlier"
            if oc in df.columns:
                o = df[df[oc]]
                ax.scatter(o["Timestamp"], o[col], color="red", s=50, zorder=5,
                           label="Outlier (IQR)")
            ax.set_title(s.label)
            ax.set_ylabel(s.unit)
            ax.legend(loc="upper right", fontsize=8)
            ax.grid(True, ls="--", alpha=0.5)
        if group:
            axs[min(len(group), nrows) - 1, c].set_xlabel("Time")
            axs[min(len(group), nrows) - 1, c].xaxis.set_tick_params(labelbottom=True)
    fig.tight_layout()
    return fig


def plot_dashboard(df: pd.DataFrame, panels: Sequence[Mapping], title: str) -> plt.Figure:
    """Stacked panels.  Panel dicts:

    * ``{"kind": "treatment", "base": "F_feed", "title": ..., "ylabel": ...}``
    * ``{"kind": "closure", "threshold": 1.0}``
    * ``{"kind": "kpi", "col": "KPI_x_%", "title": ..., "ylabel": ..., "color": ...,
         "target": 90.0}``
    """
    n = len(panels)
    fig, axs = plt.subplots(n, 1, figsize=(14, 3.5 * n), sharex=True, squeeze=False)
    axs = axs[:, 0]
    fig.suptitle(title, fontsize=13, fontweight="bold")
    t = df["Timestamp"]
    for ax, p in zip(axs, panels):
        kind = p["kind"]
        if kind == "treatment":
            b = p["base"]
            ax.plot(t, df[f"{b}_raw"], color="lightgray", label="Raw")
            ax.plot(t, df[f"{b}_filtered"], color="blue", alpha=0.6, label="Filtered (MA)")
            if f"{b}_rec" in df.columns:
                ax.plot(t, df[f"{b}_rec"], color="red", ls="--", label="Reconciled (WLS)")
        elif kind == "closure":
            ax.plot(t, df["Error_Mass_Before_%"], color="orange",
                    label="Error before reconciliation")
            ax.axhline(0, color="green", ls="--", label="Reconciled balance (0 %)")
            ax.axhline(p["threshold"], color="red", ls=":",
                       label=f"Tolerance ({p['threshold']} %)")
            if "GrossError" in df.columns and df["GrossError"].any():
                g = df[df["GrossError"]]
                ax.scatter(g["Timestamp"], g["Error_Mass_Before_%"], marker="x",
                           color="crimson", zorder=5, label="χ² gross-error flag")
        elif kind == "kpi":
            ax.plot(t, df[p["col"]], color=p.get("color", "purple"), label=p.get("label", p["title"]))
            ax.axhline(100, color="gray", ls=":")
            if p.get("target") is not None:
                ax.axhline(p["target"], color="red", ls=":", alpha=0.7,
                           label=f"Target ({p['target']:.0f} %)")
        ax.set_title(p.get("title", "Mass Conservation — Balance Closure"))
        ax.set_ylabel(p.get("ylabel", "Closure Error (%)"))
        ax.legend(fontsize=9)
        ax.grid(True)
    axs[-1].set_xlabel("Time")
    fig.tight_layout()
    return fig


def plot_summary_bars(flows: Mapping[str, float], comp_groups: Mapping[str, Sequence[float]],
                      comp_labels: Sequence[str], comp_ylabel: str,
                      energy: Mapping[str, float], comp_ylim=None) -> plt.Figure:
    """3-panel summary used by both simulation pages: stream mass flows,
    stream compositions (grouped bars) and energy duties."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 4))
    palette = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD"]

    names, vals = list(flows.keys()), list(flows.values())
    axes[0].barh(names, vals, color=palette[: len(names)])
    axes[0].set_xlabel("Flow (kg/h)")
    axes[0].set_title("Stream Mass Flows")
    for i, v in enumerate(vals):
        axes[0].text(v * 1.01, i, f"{v:,.0f}", va="center", fontsize=8)

    xp = np.arange(len(comp_labels))
    k = max(len(comp_groups), 1)
    bw = 0.8 / k
    for j, (name, series) in enumerate(comp_groups.items()):
        axes[1].bar(xp + (j - (k - 1) / 2) * bw, series, bw, label=name,
                    color=palette[(j + 1) % len(palette)])
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(comp_labels)
    axes[1].set_ylabel(comp_ylabel)
    axes[1].set_title("Stream Compositions")
    axes[1].legend(fontsize=8)
    if comp_ylim:
        axes[1].set_ylim(*comp_ylim)

    en, ev = list(energy.keys()), list(energy.values())
    axes[2].bar(en, ev, color=["#8172B2", "#CCB974", "#64B5CD"][: len(en)], width=0.4)
    axes[2].set_ylabel("Duty (kW)")
    axes[2].set_title("Energy Balance")
    for i, v in enumerate(ev):
        axes[2].text(i, v * 1.01, f"{v:.1f}", ha="center", fontsize=9)
    fig.tight_layout()
    return fig


# 5. PAGINA SCADA DE 3 PASOS

TL_GREEN = 80.0   # % of steps meeting target → green
TL_YELLOW = 60.0  # 60–80 % → yellow, < 60 % → red


@dataclass
class SignalSpec:
    base: str                 # column prefix, data lives in <base>_raw
    label: str
    unit: str
    color: str
    side: str                 # "left" | "right" in the raw-signal grid
    sigma: float              # default sensor σ
    sigma_min: float = 0.01
    sigma_max: float = 1000.0
    sigma_step: float = 1.0


@dataclass
class KPISpec:
    col: str                  # column created by compute_kpis
    name: str
    target: float
    lo: float = 50.0
    hi: float = 99.0
    step: float = 1.0
    color: str = "purple"
    plot_title: str = ""
    plot_ylabel: str = "Adherence (%)"


@dataclass
class ProcessSpec:
    key: str                                   # session-state / widget prefix
    header: str
    title: str                                 # used in figure titles
    signals: List[SignalSpec]
    rec_bases: List[str]                       # reconciled signals, A column order
    A: np.ndarray                              # constraints A·x = 0
    ref_base: str                              # closure error reference (feed)
    synthetic: Callable[[int, dict, int], pd.DataFrame]
    compute_kpis: Callable[[pd.DataFrame], pd.DataFrame]
    kpis: List[KPISpec]
    treatment_base: str
    dwsim_generate: Optional[Callable[[int, dict, int], pd.DataFrame]] = None
    dwsim_validate: Optional[Callable[[], tuple]] = None
    default_outliers: str = "12, 22, 30, 48, 55, 67, 75, 85, 92"
    default_mass_threshold: float = 1.0
    default_window: int = 5
    default_points: int = 100
    default_seed: int = 42
    kpi_help_md: str = ""
    table_cols: Sequence[str] = field(default_factory=list)
    csv_name: str = "digital_twin_results.csv"


def traffic_light(pct_ok: float) -> str:
    return "🟢" if pct_ok >= TL_GREEN else ("🟡" if pct_ok >= TL_YELLOW else "🔴")


def run_analysis(spec: ProcessSpec, df_with_outliers: pd.DataFrame, window: int,
                 sigmas: dict) -> pd.DataFrame:
    """Pure function (no Streamlit): filter → reconcile → KPIs."""
    bases = [s.base for s in spec.signals]
    df_f = clean_and_filter(df_with_outliers, bases, window)
    df_r = reconcile_df(df_f, spec.rec_bases, [sigmas[b] for b in spec.rec_bases],
                        spec.A, spec.ref_base)
    return spec.compute_kpis(df_r)


def render_scada_page(spec: ProcessSpec) -> None:
    k = spec.key
    bases = [s.base for s in spec.signals]
    st.header(spec.header)
    st.markdown(
        "Follow the **three steps** below. Each step uses the result of the previous one; "
        "sidebar changes take effect when the corresponding button is pressed."
    )
    st.markdown("---")

    dwsim_ok, dwsim_msg = (spec.dwsim_validate() if spec.dwsim_validate
                           else (False, "No DWSIM generator for this process."))

    # ── sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("🔧 Analysis Parameters")
        with st.expander("1. Data Generation", expanded=True):
            use_dwsim = st.checkbox(
                "Use DWSIM for data generation", value=False, key=f"{k}_use_dwsim",
                disabled=not (dwsim_ok and spec.dwsim_generate is not None),
                help="Requires DWSIM. Falls back to synthetic generation if unavailable.")
            n_points = st.slider("Number of SCADA points", 50, 300, spec.default_points, 10,
                                 key=f"{k}_n")
            seed = int(st.number_input("Random seed", 0, 9999, spec.default_seed, key=f"{k}_seed"))
        with st.expander("2. Sensor Noise (σ)", expanded=False):
            sigmas = {
                s.base: st.number_input(f"σ {s.label} ({s.unit})", float(s.sigma_min),
                                        float(s.sigma_max), float(s.sigma), float(s.sigma_step),
                                        key=f"{k}_sig_{s.base}")
                for s in spec.signals
            }
        with st.expander("3. Outlier Injection", expanded=False):
            use_random = st.checkbox("Use random outliers", value=False, key=f"{k}_rand")
            if use_random:
                outlier_frac = st.slider("Outlier fraction", 0.0, 0.20, 0.05, 0.01, key=f"{k}_frac")
                idx_text = ""
            else:
                idx_text = st.text_input("Outlier indices (0-based, comma-separated)",
                                         spec.default_outliers, key=f"{k}_idx")
                outlier_frac = 0.0
        with st.expander("4. Filtering & Reconciliation", expanded=False):
            window = st.slider("Moving average window W", 3, 21, spec.default_window, 2,
                               key=f"{k}_win", help="Centred MA; even values are rounded up.")
            if window % 2 == 0:
                window += 1
        with st.expander("5. KPI Targets", expanded=False):
            targets = {kp.col: st.slider(f"{kp.name} target (%)", kp.lo, kp.hi, kp.target,
                                         kp.step, key=f"{k}_t_{kp.col}") for kp in spec.kpis}
            thr_mass = st.slider("Max. Mass Balance Error (%)", 0.5, 10.0,
                                 float(spec.default_mass_threshold), 0.5, key=f"{k}_tmass")

    # ── step 1 ───────────────────────────────────────────────────────────────
    st.subheader("🔵 Step 1 — Generate SCADA Data")
    if use_dwsim and dwsim_ok:
        st.info(f"🔬 DWSIM mode active. {dwsim_msg}")
        label = "📊 Generate DWSIM Data"
    else:
        if not dwsim_ok:
            st.caption(f"DWSIM not available → synthetic data. ({dwsim_msg})")
        label = "▶ Generate Raw Data"

    if st.button(label, key=f"{k}_btn_gen"):
        if n_points <= window:
            st.error(f"❌ Number of points ({n_points}) must exceed the filter window ({window}).")
        else:
            df_raw = None
            if use_dwsim and dwsim_ok and spec.dwsim_generate is not None:
                with st.spinner("Running DWSIM once per time step…"):
                    try:
                        df_raw = spec.dwsim_generate(n_points, sigmas, seed)
                        st.success("✅ Data generated from DWSIM.")
                    except Exception as exc:  # noqa: BLE001
                        st.warning(f"⚠️ DWSIM failed ({exc}). Using synthetic generation.")
            if df_raw is None:
                df_raw = spec.synthetic(n_points, sigmas, seed)
            st.session_state[f"{k}__df_raw"] = df_raw
            for suffix in ("df_out", "df_iqr", "df_final", "idx", "thr"):
                st.session_state.pop(f"{k}__{suffix}", None)

    if f"{k}__df_raw" in st.session_state:
        df_raw = st.session_state[f"{k}__df_raw"]
        st.success(f"Data generated — {len(df_raw)} time points.")
        fig = plot_raw_signals(df_raw, spec.signals,
                               f"SCADA Raw Signals — {spec.title} — Signals with Gaussian Noise")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("👆 Press the button to generate data.")
    st.markdown("---")

    # ── step 2 ───────────────────────────────────────────────────────────────
    st.subheader("🟡 Step 2 — Outlier Injection and IQR Detection")
    if f"{k}__df_raw" not in st.session_state:
        st.info("Complete Step 1 first.")
    else:
        if st.button("Inject Outliers", key=f"{k}_btn_out"):
            df_raw = st.session_state[f"{k}__df_raw"]
            n = len(df_raw)
            if use_random:
                rng = np.random.default_rng(seed + 1)
                n_out = max(1, int(n * outlier_frac)) if outlier_frac > 0 else 0
                indices = sorted(int(i) for i in rng.choice(n, size=n_out, replace=False))
            else:
                try:
                    indices = parse_indices(idx_text)
                except ValueError:
                    st.error("Invalid index list — use integers separated by commas: 10, 25, 40")
                    indices = []
            df_out = inject_outliers(df_raw, indices, bases, seed)
            st.session_state[f"{k}__df_out"] = df_out
            st.session_state[f"{k}__df_iqr"] = add_iqr_flags(df_out, bases)
            st.session_state[f"{k}__idx"] = indices
            st.session_state.pop(f"{k}__df_final", None)

        if f"{k}__df_iqr" in st.session_state:
            df_iqr = st.session_state[f"{k}__df_iqr"]
            out_cols = [f"{b}_raw_outlier" for b in bases]
            st.success(f"Outliers injected at indices: {st.session_state[f'{k}__idx']}  |  "
                       f"IQR detected: {int(df_iqr[out_cols].any(axis=1).sum())} affected rows")
            fig = plot_raw_signals(df_iqr, spec.signals,
                                   f"SCADA Raw Signals — {spec.title} — IQR Anomaly Detection")
            st.pyplot(fig)
            plt.close(fig)
            with st.expander("📌 Outlier Count per Sensor"):
                st.table(pd.DataFrame(
                    {"Outliers (IQR)": [int(df_iqr[f"{b}_raw_outlier"].sum()) for b in bases]},
                    index=[s.label for s in spec.signals]))
        else:
            st.info("👆 Press **Inject Outliers** to continue.")
    st.markdown("---")

    # ── step 3 ───────────────────────────────────────────────────────────────
    st.subheader("🟢 Step 3 — MA Filter → WLS Reconciliation → KPIs")
    if f"{k}__df_out" not in st.session_state:
        st.info("Complete Steps 1 and 2 first.")
        return
    if st.button("Run Analysis", key=f"{k}_btn_run"):
        with st.spinner("Filtering and reconciling…"):
            st.session_state[f"{k}__df_final"] = run_analysis(
                spec, st.session_state[f"{k}__df_out"], window, sigmas)
            st.session_state[f"{k}__thr"] = {"targets": dict(targets), "mass": thr_mass}

    if f"{k}__df_final" not in st.session_state:
        st.info("👆 Press ** Run Analysis** to view reconciliation results and KPIs.")
        return

    df = st.session_state[f"{k}__df_final"]
    thr = st.session_state[f"{k}__thr"]
    st.success(f"Analysis complete — {len(df)} usable time steps after filtering.")

    cols = st.columns(len(spec.kpis) + 1)
    for c, kp in zip(cols, spec.kpis):
        tgt = thr["targets"][kp.col]
        avg = df[kp.col].mean()
        pct = (df[kp.col] >= tgt).mean() * 100
        c.metric(f"{traffic_light(pct)} {kp.name}", f"{avg:.1f} %",
                 delta=f"{avg - tgt:+.1f}% vs target", help=f"{pct:.0f}% of steps ≥ {tgt}%")
    avg_err = df["Error_Mass_Before_%"].mean()
    pct_m = (df["Error_Mass_Before_%"] <= thr["mass"]).mean() * 100
    cols[-1].metric(f"{traffic_light(pct_m)} Mass Balance Error", f"{avg_err:.2f} %",
                    delta=f"{avg_err - thr['mass']:+.2f}% vs threshold", delta_color="inverse",
                    help=f"{pct_m:.0f}% of steps within ±{thr['mass']}%")
    n_gross = int(df["GrossError"].sum())
    if n_gross:
        st.warning(f"χ² global test flags **{n_gross}** time steps with a probable gross error "
                   "(sensor bias/leak) that the MA filter did not remove.")

    with st.expander("ℹ️ How to interpret these KPIs"):
        st.markdown(f"""
**Traffic light** — 🟢 target met in ≥ {TL_GREEN:.0f} % of steps · 🟡 {TL_YELLOW:.0f}–{TL_GREEN:.0f} % · 🔴 < {TL_YELLOW:.0f} %.

**Delta** — average KPI minus target (for Mass Balance Error the colour is inverted).

**Mass Balance Error** — closure of the first balance constraint before reconciliation
(after reconciliation it is exactly 0). **χ² global test** — γ = rᵀ(AΣAᵀ)⁻¹r compared with
χ²(95 %); a flag means the residual is larger than sensor noise can explain.

{spec.kpi_help_md}

> Results reflect the **last run**. Changing sidebar parameters requires pressing **Run Analysis** again.
""")
    st.markdown("---")

    panels = [{"kind": "treatment", "base": spec.treatment_base,
               "title": f"Signal Treatment: {spec.treatment_base}",
               "ylabel": next(s.unit for s in spec.signals if s.base == spec.treatment_base)},
              {"kind": "closure", "threshold": thr["mass"]}]
    panels += [{"kind": "kpi", "col": kp.col, "title": kp.plot_title or f"KPI: {kp.name}",
                "ylabel": kp.plot_ylabel, "color": kp.color, "label": kp.name,
                "target": thr["targets"][kp.col]} for kp in spec.kpis]
    fig = plot_dashboard(df, panels, f"Digital Twin Results — {spec.title}")
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("📋 View Reconciled Data Table"):
        tcols = [c for c in (spec.table_cols or df.columns) if c in df.columns]
        disp = df[tcols]
        st.dataframe(disp.round(3), width="stretch")
        st.download_button("⬇️ Download CSV", data=disp.to_csv(index=False).encode("utf-8"),
                           file_name=spec.csv_name, mime="text/csv", key=f"{k}_dl")