"""
CONFIGURATION FILE
Central control panel for the Ethanol Distillation Digital Twin.
Defines paths, base operating conditions, sensor uncertainties, and KPI targets.
"""
import os

# ==========================================
# 1. SYSTEM PATHS
# ==========================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))


def _candidate_dwsim_dirs():
    """Folders where DWSIM is usually installed, newest first.
    The first one that contains DWSIM.Automation.dll wins."""
    if os.name == "nt":
        la = os.environ.get("LOCALAPPDATA") or os.path.expandvars("%LOCALAPPDATA%")
        pf = os.environ.get("ProgramFiles") or r"C:\Program Files"
        return [
            os.path.join(la, "Programs", "DWSIM"),   # DWSIM 10 installer default (per user)
            os.path.join(pf, "DWSIM"),               # DWSIM 9/10 "install for all users"
            os.path.join(pf, "DWSIM 10"),
            os.path.join(la, "DWSIM"),               # DWSIM 8/9 per-user installer
            os.path.join(la, "DWSIM8"),
        ]
    return ["/usr/lib/dwsim", "/usr/local/lib/dwsim", "/opt/dwsim",          # Linux .deb
            "/Applications/DWSIM.app/Contents/MonoBundle"]                   # macOS


def _find_dwsim_dir():
    for d in _candidate_dwsim_dirs():
        if os.path.isfile(os.path.join(d, "DWSIM.Automation.dll")):
            return d
    return _candidate_dwsim_dirs()[0]


# Resolution order (works on any PC, no user name hard-coded):
#   1. Environment variable DWSIM_INSTALL_PATH (only for unusual install folders)
#   2. First folder from _candidate_dwsim_dirs() that holds DWSIM.Automation.dll
DWSIM_INSTALL_PATH = os.environ.get("DWSIM_INSTALL_PATH", _find_dwsim_dir())

# .NET runtime used by pythonnet to host DWSIM:
#   "auto"    -> coreclr for DWSIM 10 (.NET 10 build: coreclr.dll, *.runtimeconfig.json
#                or DWSIM.Automation.FluentAPI.dll present), otherwise netfx on Windows
#   "netfx"   -> .NET Framework 4.x (DWSIM 8/9 Windows builds)
#   "coreclr" -> .NET 8/10 (DWSIM Linux builds, .NET 10 builds of DWSIM 10)
DWSIM_DOTNET_RUNTIME = os.environ.get("DWSIM_DOTNET_RUNTIME", "auto")
# Target framework written to the temporary runtimeconfig.json for coreclr
DWSIM_DOTNET_VERSION = os.environ.get("DWSIM_DOTNET_VERSION", "10.0.0")

# DWSIM simulation files
SIMULATION_FILE = os.path.join(CURRENT_DIR, "ethanol.dwxmz")      # distillation
BIO_SIMULATION_FILE = os.path.join(CURRENT_DIR, "fermenter.dwxmz")  # bioreactor

# Output files
RAW_DATA_FILE = os.path.join(CURRENT_DIR, "scada_data_raw.csv")
CLEAN_DATA_FILE = os.path.join(CURRENT_DIR, "scada_data_clean.csv")
RESULTS_FILE = os.path.join(CURRENT_DIR, "digital_twin_results.csv")

# ==========================================
# 2. DWSIM STREAM / EQUIPMENT TAGS  (distillation)
# ==========================================
# These names MUST match the DWSIM flowsheet exactly
TAG_FEED = "Feed"
TAG_TOP = "Top"
TAG_BOTTOM = "Bottom"
TAG_COLUMN = "SCOL-1"
TAG_R_COND = "R_cond"     # Condenser duty (energy stream)
TAG_Q_REB = "Q_reb"       # Reboiler duty (energy stream)

# ==========================================
# 3. BASE OPERATING CONDITIONS (from DWSIM steady-state)
# ==========================================
# Design point = DWSIM 10 ShortcutColumn run: 100 kmol/h, 10 mol% EtOH, 30 °C,
# 1.5 bar, x_D,EtOH 0.80, x_B,EtOH 0.01, R = 1.3·R_min (R = 5.33), total condenser
FLOW_FEED_BASE = 2082.06   # kg/h
SPLIT_TOP = 0.2214         # distillate / feed (mass) = 460.93 / 2082.06
SPLIT_BOTTOM = 0.7786      # bottoms / feed (mass)    = 1621.15 / 2082.06
Q_COND_BASE = 789.58       # kW
Q_REB_BASE = 1004.03       # kW
TARGET_ETHANOL_TOP = 0.80  # mol fraction ethanol in distillate
ETOH_WATER_AZEOTROPE = 0.894  # mol fraction at 1 atm (ordinary distillation limit)

# ==========================================
# 4. SENSOR UNCERTAINTIES (Standard Deviations)
# ==========================================
# Same relative noise as the original 10 000 kg/h case (≈3–4 % of each signal)
SIGMA_FEED = 75.0      # kg/h  (≈3.5 %)
SIGMA_TOP = 20.0       # kg/h  (≈4.3 %)
SIGMA_BOTTOM = 50.0    # kg/h  (≈3.1 %)
SIGMA_Q_COND = 26.0    # kW    (≈3.3 %)
SIGMA_Q_REB = 33.0     # kW    (≈3.3 %)

# ==========================================
# 5. DATA GENERATION SETTINGS
# ==========================================
N_POINTS = 100
WINDOW_SIZE = 5
SEED = 42

# ==========================================
# 6. KPI THRESHOLDS
# ==========================================
MAX_MASS_BALANCE_ERROR = 1.0    # %
MAX_ENERGY_BALANCE_ERROR = 2.0  # %

# ==========================================
# 7. DWSIM API CONFIGURATION
# ==========================================
USE_DWSIM_LIVE = False
DWSIM_DLL_PATH = os.path.join(DWSIM_INSTALL_PATH, "DWSIM.Automation.dll")
STREAM_PROPERTIES = ["MassFlow", "Temperature", "Pressure", "MolarFlow"]
EQUIPMENT_PROPERTIES = ["DutyCondenser", "DutyReboiler", "RefluxRatio"]
PERTURBATION_TYPE = "sinusoidal"
PERTURBATION_AMPLITUDE = 100.0     # kg/h applied to feed flow (≈5 % of the base)

# ==========================================
# 8. PARAMETRIC STUDY CONFIGURATION
# ==========================================
FEED_TEMP_RANGE = (25, 40)
FEED_PRESSURE_RANGE = (1.0, 3.0)
FEED_ETHANOL_RANGE = (0.05, 0.15)
REFLUX_RATIO_RANGE = (0.5, 3.0)

# Feed enters the column close to column pressure (the old 10 bar default made
# the analytic q-value meaningless for an atmospheric column).
DEFAULT_FEED_CONDITIONS = {
    "molar_flow": 100,   # kmol/h
    "temperature": 30,   # °C
    "pressure": 1.5,     # bar
    "composition": {"Ethanol": 0.1, "Water": 0.9},
}

# hk_distillate = 0.20 -> x_D,EtOH = 0.80 = TARGET_ETHANOL_TOP (below azeotrope)
DEFAULT_COLUMN_PARAMETERS = {
    "light_key": "Ethanol",
    "heavy_key": "Water",
    "lk_bottoms": 0.01,
    "hk_distillate": 0.20,
    "reflux_ratio": 1.1,
}

# ==========================================================================
# 9. BIOREACTOR (continuous anaerobic ethanol fermentation, S. cerevisiae)
# ==========================================================================
# DWSIM 10 tags (build fermenter.dwxmz with these names, see the guide)
BIO_TAG_FEED = "Must"          # liquid feed  -> bioreactor inlet port 0
BIO_TAG_BROTH = "Beer"         # broth outlet -> outlet port 0
BIO_TAG_OFFGAS = "Offgas"      # gas outlet   -> outlet port 1
BIO_TAG_REACTOR = "BR-1"       # DWSIM Bioreactor unit operation
BIO_TAG_DUTY = "Q_ferm"        # optional energy stream (Heat Duty)

# DWSIM compound names (check with DWSIMInterface.get_available_compounds())
BIO_COMPOUNDS = {
    "water": "Water",
    "substrate": "Glucose",
    "product": "Ethanol",
    "co2": "Carbon dioxide",
    "nsource": "Ammonia",
    "biomass": "Biomass_Yeast_Scerevisiae",
}

# Design point
BIO_VOLUME_M3 = 50.0           # working volume
BIO_FEED_BASE = 3600.0         # kg/h liquid feed (must)
BIO_S_FEED = 100.0             # g/L glucose in feed
BIO_RHO = 1000.0               # kg/m3 broth density (assumed constant)
BIO_T_C = 30.0                 # °C fermentation temperature
BIO_P_BAR = 1.01325

# Kinetics (Monod family) and yields  -- same parameters DWSIM 10 uses
BIO_MU_MAX = 0.45              # 1/h
BIO_KS = 0.5                   # g/L
BIO_KI = 150.0                 # g/L (Haldane only)
BIO_YXS = 0.10                 # g biomass / g glucose
BIO_YPS = 0.45                 # g ethanol / g glucose
BIO_MS = 0.0                   # g glucose / g biomass / h (maintenance)
BIO_KD = 0.0                   # 1/h (death rate)
BIO_YPS_THEORETICAL = 0.511    # Gay-Lussac: 2*46.07/180.16
BIO_DH_FERM = -69.0            # kJ/mol glucose -> 2 EtOH(l) + 2 CO2(g)

# Sensor uncertainties
BIO_SIGMA_FEED = 60.0          # kg/h
BIO_SIGMA_BROTH = 60.0         # kg/h
BIO_SIGMA_GAS = 8.0            # kg/h
BIO_SIGMA_S = 0.05             # g/L
BIO_SIGMA_P = 1.0              # g/L
BIO_SIGMA_X = 0.4              # g/L
BIO_SIGMA_T = 0.2              # °C
BIO_SIGMA_Q = 3.0              # kW

BIO_PERTURBATION_AMPLITUDE = 300.0  # kg/h on feed flow
BIO_TARGET_YIELD_ADH = 90.0         # % adherence to design Y_P/S
BIO_TARGET_CONVERSION = 95.0        # % glucose conversion
BIO_FEED_NH3_FRAC = 0.005           # mass fraction ammonia in feed (N source)
BIO_FEED_X_FRAC = 0.001             # mass fraction biomass in feed (inoculum)
