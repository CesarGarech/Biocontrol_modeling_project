"""
DWSIM DATA GENERATOR
Uses DWSIMInterface to run live DWSIM simulations and produce DataFrames
compatible with the existing Digital Twin pipeline.
"""
import importlib.util
import logging
import os
import platform
from typing import Optional, Tuple

from matplotlib.pylab import seed
import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)

# Import DWSIMInterface at module level so it can be patched in tests.
# On hosts without pythonnet the import will succeed because dwsim_interface
# itself only imports clr inside __init__; DWSIMInterfaceError is always
# available.
try:
    from dwsim_interface import DWSIMInterface, DWSIMInterfaceError  # noqa: F401
except Exception:  # pragma: no cover — only happens in unusual environments
    DWSIMInterface = None  # type: ignore[assignment,misc]
    DWSIMInterfaceError = RuntimeError  # type: ignore[assignment,misc]

# Conversion constants
KG_S_TO_KG_H = 3600.0          # kg/s  → kg/h
W_TO_KW = 1e-3                  # W     → kW
MOL_S_TO_KMOL_H = 3.6          # mol/s → kmol/h


def validate_dwsim_installation(simulation_file: Optional[str] = None) -> Tuple[bool, str]:
    """
    Check that DWSIM is installed and the simulation file exists.

    Returns
    -------
    (is_valid, message) : (bool, str)
        ``is_valid`` is ``True`` when all checks pass.
        ``message`` provides a human-readable status summary.
    """
    sim_file = simulation_file or config.SIMULATION_FILE
    issues = []

    # 1. Platform check
    if platform.system() != "Windows":
        issues.append(
            f"DWSIM Automation is primarily supported on Windows "
            f"(current platform: {platform.system()}). "
            "Mono-based operation may be possible but is untested."
        )

    # 2. Installation directory
    if not os.path.isdir(config.DWSIM_INSTALL_PATH):
        issues.append(
            f"DWSIM installation directory not found: "
            f"{config.DWSIM_INSTALL_PATH!r}. "
            "Update DWSIM_INSTALL_PATH in Simulation/config.py."
        )

    # 3. Automation DLL
    dll_path = config.DWSIM_DLL_PATH
    if os.path.isdir(config.DWSIM_INSTALL_PATH) and not os.path.isfile(dll_path):
        issues.append(
            f"DWSIM.Automation.dll not found at {dll_path!r}. "
            "Ensure DWSIM 8+ is installed."
        )

    # 4. Simulation file
    if not os.path.isfile(sim_file):
        issues.append(
            f"Simulation file not found: {sim_file!r}."
        )

    # 5. pythonnet
    if importlib.util.find_spec("pythonnet") is None:
        issues.append(
            "pythonnet is not installed. "
            "Install it with: pip install pythonnet>=3.0.3"
        )

    if issues:
        return False, " | ".join(issues)

    return True, (
        f"DWSIM installation OK at {config.DWSIM_INSTALL_PATH!r}, "
        f"simulation file found: {sim_file!r}."
    )


def generate_dwsim_data(
    n_points: int,
    perturbations: Optional[np.ndarray] = None,
    sigmas: Optional[dict] = None,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """
    Run *n_points* DWSIM simulations with varying feed conditions and return
    a DataFrame with the same columns as
    :func:`data_processor.generate_raw_data`.

    Each simulation point:

    1. Sets the feed mass-flow to *base + perturbation[i]*.
    2. Calls ``CalculateFlowsheet``.
    3. Extracts stream and equipment properties.
    4. Adds Gaussian sensor noise identical to the synthetic pipeline.

    Parameters
    ----------
    n_points : int
        Number of simulation points (time steps) to generate.
    perturbations : array-like of float, optional
        Feed-flow perturbations in kg/h for each point.  Length must equal
        *n_points*.  If ``None`` a sinusoidal pattern of
        ±:data:`config.PERTURBATION_AMPLITUDE` kg/h is used.

    Returns
    -------
    pandas.DataFrame
        Columns: ``Timestamp``, ``F_feed_raw``, ``F_top_raw``,
        ``F_bottom_raw``, ``Q_cond_raw``, ``Q_reb_raw``
        (identical to ``data_processor.generate_raw_data()`` output).

    Raises
    ------
    RuntimeError
        If DWSIM validation fails and no fallback data can be produced.
    """
    rng = np.random.default_rng(seed)
    sig = {
        "F_feed": config.SIGMA_FEED, "F_top": config.SIGMA_TOP,
        "F_bottom": config.SIGMA_BOTTOM, "Q_cond": config.SIGMA_Q_COND,
        "Q_reb": config.SIGMA_Q_REB,
    }
    sig.update(sigmas or {})

    if perturbations is None:
        perturbations = (
            np.sin(np.linspace(0, np.pi, n_points))
            * config.PERTURBATION_AMPLITUDE
        )
    perturbations = np.asarray(perturbations, dtype=float)
    if len(perturbations) != n_points:
        raise ValueError(
            f"perturbations length ({len(perturbations)}) must equal "
            f"n_points ({n_points})."
        )

    timestamp = pd.date_range(
        start="2026-03-16 08:00", periods=n_points, freq="h"
    )

    records = []
    logger.info(
        "Starting DWSIM data generation: %d simulation points.", n_points
    )

    with DWSIMInterface(config.DWSIM_INSTALL_PATH) as dwsim:
        dwsim.load_simulation(config.SIMULATION_FILE)

        for i, delta in enumerate(perturbations):
            target_flow_kg_h = config.FLOW_FEED_BASE + delta
            # DWSIM uses SI units (kg/s) internally
            target_flow_kg_s = target_flow_kg_h / KG_S_TO_KG_H
            try:
                dwsim.set_stream_mass_flow(config.TAG_FEED, target_flow_kg_h)
                dwsim.run_simulation()

                # ---- Extract stream properties --------------------------------
                feed_flow = (
                    dwsim.get_stream_property(config.TAG_FEED, "MassFlow")
                    * KG_S_TO_KG_H
                )
                top_flow = (
                    dwsim.get_stream_property(config.TAG_TOP, "MassFlow")
                    * KG_S_TO_KG_H
                )
                bottom_flow = (
                    dwsim.get_stream_property(config.TAG_BOTTOM, "MassFlow")
                    * KG_S_TO_KG_H
                )

                # ---- Extract equipment duties --------------------------------
                q_cond = abs(
                    dwsim.get_equipment_property(
                        config.TAG_R_COND, "Duty"
                    )
                ) * W_TO_KW
                q_reb = abs(
                    dwsim.get_equipment_property(
                        config.TAG_Q_REB, "Duty"
                    )
                ) * W_TO_KW

            except DWSIMInterfaceError as exc:
                logger.warning(
                    "Point %d/%d failed (%s). Using base values.", i + 1, n_points, exc
                )
                feed_flow = config.FLOW_FEED_BASE + delta
                top_flow = feed_flow * config.SPLIT_TOP
                bottom_flow = feed_flow * config.SPLIT_BOTTOM
                q_cond = config.Q_COND_BASE
                q_reb = config.Q_REB_BASE

            # ---- Add Gaussian sensor noise ----------------------------------
            records.append(
                            {
                                "Timestamp": timestamp[i],
                                "F_feed_raw": float(rng.normal(feed_flow, sig["F_feed"])),
                                "F_top_raw": float(rng.normal(top_flow, sig["F_top"])),
                                "F_bottom_raw": float(rng.normal(bottom_flow, sig["F_bottom"])),
                                "Q_cond_raw": float(rng.normal(q_cond, sig["Q_cond"])),
                                "Q_reb_raw": float(rng.normal(q_reb, sig["Q_reb"])),
                            }
                        )

            if (i + 1) % 10 == 0 or (i + 1) == n_points:
                logger.info("  Progress: %d / %d points", i + 1, n_points)

    df = pd.DataFrame(records)
    logger.info("DWSIM data generation complete (%d rows).", len(df))
    return df

def generate_dwsim_bio_data(
    n_points: int,
    perturbations: Optional[np.ndarray] = None,
    sigmas: Optional[dict] = None,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """
    Same idea as :func:`generate_dwsim_data` for the DWSIM 10 Bioreactor
    (``config.BIO_SIMULATION_FILE``).

    Returns
    -------
    pandas.DataFrame
        Columns: ``Timestamp``, ``F_feed_raw``, ``F_broth_raw``, ``F_gas_raw``
        (kg/h), ``S_raw``, ``P_raw``, ``X_raw`` (g/L), ``T_raw`` (°C),
        ``Q_cool_raw`` (kW).
    """
    rng = np.random.default_rng(seed)
    sig = {
        "F_feed": config.BIO_SIGMA_FEED, "F_broth": config.BIO_SIGMA_BROTH,
        "F_gas": config.BIO_SIGMA_GAS, "S": config.BIO_SIGMA_S,
        "P": config.BIO_SIGMA_P, "X": config.BIO_SIGMA_X,
        "T": config.BIO_SIGMA_T, "Q_cool": config.BIO_SIGMA_Q,
    }
    sig.update(sigmas or {})

    if perturbations is None:
        perturbations = (
            np.sin(np.linspace(0, np.pi, n_points))
            * config.BIO_PERTURBATION_AMPLITUDE
        )
    perturbations = np.asarray(perturbations, dtype=float)
    if len(perturbations) != n_points:
        raise ValueError(
            f"perturbations length ({len(perturbations)}) must equal "
            f"n_points ({n_points})."
        )

    timestamp = pd.date_range(
        start="2026-03-16 08:00", periods=n_points, freq="h"
    )

    records = []
    logger.info(
        "Starting DWSIM bioreactor data generation: %d simulation points.", n_points
    )

    with DWSIMInterface(config.DWSIM_INSTALL_PATH) as dwsim:
        dwsim.load_simulation(config.BIO_SIMULATION_FILE)

        for i, delta in enumerate(perturbations):
            target_flow_kg_h = config.BIO_FEED_BASE + delta
            dwsim.set_stream_mass_flow(config.BIO_TAG_FEED, target_flow_kg_h)
            dwsim.run_simulation()

            # ---- Bioreactor results (Result_S_gL, Result_P_gL, ...) ---------
            res = dwsim.get_bioreactor_results(config.BIO_TAG_REACTOR)
            S = res.get("S_gL") or 0.0
            P = res.get("P_gL") or 0.0
            X = res.get("X_gL") or 0.0

            # ---- Stream properties ------------------------------------------
            feed_flow = (
                dwsim.get_stream_property(config.BIO_TAG_FEED, "MassFlow")
                * KG_S_TO_KG_H
            )
            broth_flow = (
                dwsim.get_stream_property(config.BIO_TAG_BROTH, "MassFlow")
                * KG_S_TO_KG_H
            )
            try:
                gas_flow = (
                    dwsim.get_stream_property(config.BIO_TAG_OFFGAS, "MassFlow")
                    * KG_S_TO_KG_H
                )
            except DWSIMInterfaceError:
                gas_flow = max(feed_flow - broth_flow, 0.0)

            # ---- Cooling duty ------------------------------------------------
            # In anaerobic mode DWSIM sets the metabolic heat to 0, so it is
            # estimated from the ethanol produced: -69 kJ/mol glucose,
            # 2 mol ethanol (92.14 g) per mol glucose.
            q_cool = res.get("Q_duty_kW")
            if q_cool is None or abs(q_cool) < 1e-6:
                etoh_kg_h = P * broth_flow / config.BIO_RHO
                q_cool = etoh_kg_h / 0.09214 * (-config.BIO_DH_FERM) / 3600.0

            t_out = res.get("T_out_K")
            t_c = (t_out - 273.15) if t_out else config.BIO_T_C

            # ---- Add Gaussian sensor noise ----------------------------------
            records.append(
                {
                    "Timestamp": timestamp[i],
                    "F_feed_raw": float(rng.normal(feed_flow, sig["F_feed"])),
                    "F_broth_raw": float(rng.normal(broth_flow, sig["F_broth"])),
                    "F_gas_raw": float(rng.normal(gas_flow, sig["F_gas"])),
                    "S_raw": max(float(rng.normal(S, sig["S"])), 0.0),
                    "P_raw": float(rng.normal(P, sig["P"])),
                    "X_raw": float(rng.normal(X, sig["X"])),
                    "T_raw": float(rng.normal(t_c, sig["T"])),
                    "Q_cool_raw": float(rng.normal(abs(q_cool), sig["Q_cool"])),
                }
            )

            if (i + 1) % 10 == 0 or (i + 1) == n_points:
                logger.info("  Progress: %d / %d points", i + 1, n_points)

    df = pd.DataFrame(records)
    logger.info("DWSIM bioreactor data generation complete (%d rows).", len(df))
    return df