"""
DWSIM INTERFACE
Provides bidirectional communication between Python and DWSIM via pythonnet.
Wraps DWSIM.Automation to load, run and query flowsheet objects.

Changes vs previous version
-----------------------------
* get_equipment_property: added "CondenserPressure", "ReboilerPressure",
  "MinimumRefluxRatio", "LKMoleFractionInBottoms", "HKMoleFractionInDistillate".
* set_equipment_property: removed (was using arbitrary string names not present
  in the DWSIM API); all column writes now go through set_column_parameters().
* _get_shortcut_column: new helper that casts the flowsheet object to the
  concrete ShortcutColumn type before reading/writing properties.
"""
from __future__ import annotations

import json
import logging
import os
import platform
import sys
import tempfile
from typing import Any, Callable, Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)

# Unit-conversion constants
_KMOLH_TO_MOLS = 1000.0 / 3600.0
_KGH_TO_KGS = 1.0 / 3600.0
_CELSIUS_TO_K = 273.15
_BAR_TO_PA = 1e5

_DWSIM_SUBFOLDERS = ("", "unitops", "ppacks", "extenders", "plugins")
_DWSIM_DLLS = [
    "CapeOpen.dll",
    "DWSIM.Interfaces.dll",
    "DWSIM.GlobalSettings.dll",
    "DWSIM.SharedClasses.dll",
    "DWSIM.Thermodynamics.dll",
    "DWSIM.Thermodynamics.ThermoC.dll",
    "DWSIM.UnitOperations.dll",
    "DWSIM.Inspector.dll",
    "DWSIM.MathOps.dll",
    "DWSIM.FlowsheetBase.dll",
    "DWSIM.FlowsheetSolver.dll",
    "DWSIM.Automation.dll"
]

_RUNTIME_STATE: Dict[str, Any] = {"loaded": None, "resolver": False}


class DWSIMInterfaceError(Exception):
    """Raised when the DWSIM interface encounters a fatal error."""


# ─────────────────────────────────────────────────────────────────────────────
# .NET runtime bootstrap (runs once per Python process)
# ─────────────────────────────────────────────────────────────────────────────

def detect_runtime(install_path: str) -> str:
    """Return "coreclr" if *install_path* holds a .NET (Core) build of DWSIM,
    otherwise "netfx" on Windows and "coreclr" elsewhere."""
    if platform.system() != "Windows":
        return "coreclr"
    try:
        names = set(os.listdir(install_path))
    except OSError:
        return "netfx"
    if "coreclr.dll" in names or "hostfxr.dll" in names:
        return "coreclr"
    if any(n.endswith(".runtimeconfig.json") or n.endswith(".deps.json") for n in names):
        return "coreclr"                    # framework-dependent .NET build
    if "DWSIM.Automation.FluentAPI.dll" in names:
        return "coreclr"                    # only DWSIM 10 ships the Fluent API
    return "netfx"


def _runtime_config_file(install_path: str, version: str) -> str:
    """Use DWSIM's own framework-dependent runtimeconfig if there is one,
    otherwise write a temporary one targeting .NET *version*."""
    try:
        for n in os.listdir(install_path):
            if n.endswith(".runtimeconfig.json") and n.lower().startswith("dwsim"):
                p = os.path.join(install_path, n)
                with open(p, encoding="utf-8") as fh:
                    opts = json.load(fh).get("runtimeOptions", {})
                if "framework" in opts or "frameworks" in opts:
                    return p
    except (OSError, ValueError):
        pass
    major = version.split(".")[0]
    # DWSIM 10 engine assemblies target net10.0 (Avalonia UI, no Windows Forms),
    # so the base .NET runtime is enough.
    cfg = {"runtimeOptions": {"tfm": f"net{major}.0",
                              "framework": {"name": "Microsoft.NETCore.App", "version": version},
                              "rollForward": "LatestMajor"}}
    path = os.path.join(tempfile.gettempdir(), "dwsim_pythonnet.runtimeconfig.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh)
    return path


def load_dotnet_runtime(install_path: str, mode: str = "auto",
                        version: str = "10.0.0") -> str:
    """Load the .NET runtime into this process.  Safe to call many times."""
    if _RUNTIME_STATE["loaded"]:
        return _RUNTIME_STATE["loaded"]
    try:
        import pythonnet  # type: ignore[import]
    except ImportError as exc:
        raise DWSIMInterfaceError(
            "pythonnet is not installed.  Install it with: pip install \"pythonnet>=3.0.3\""
        ) from exc

    if pythonnet.get_runtime_info() is not None:     # someone already loaded it
        _RUNTIME_STATE["loaded"] = str(pythonnet.get_runtime_info().kind)
        return _RUNTIME_STATE["loaded"]

    chosen = detect_runtime(install_path) if mode == "auto" else mode
    try:
        if chosen == "coreclr":
            pythonnet.load("coreclr",
                           runtime_config=_runtime_config_file(install_path, version))
        elif chosen == "netfx":
            pythonnet.load("netfx")
        else:
            pythonnet.load(chosen)
    except Exception as exc:
        raise DWSIMInterfaceError(
            f"Could not start the .NET runtime '{chosen}': {exc}.  "
            "For coreclr (DWSIM 10) install the .NET 10 Runtime x64 from Microsoft; "
            "for netfx (DWSIM 8/9) install .NET Framework 4.8."
        ) from exc
    _RUNTIME_STATE["loaded"] = chosen
    logger.info("pythonnet runtime loaded: %s", chosen)
    return chosen


def _install_assembly_resolver(search_dirs: List[str]) -> None:
    """Resolve DWSIM dependencies from the install folders (netfx + coreclr)."""
    if _RUNTIME_STATE["resolver"]:
        return
    from System import AppDomain, ResolveEventHandler  # type: ignore[import]
    from System.Reflection import Assembly, AssemblyName  # type: ignore[import]

    def _resolve(_sender, args):
        try:
            simple = AssemblyName(args.Name).Name
        except Exception:
            return None
        for d in search_dirs:
            p = os.path.join(d, simple + ".dll")
            if os.path.isfile(p):
                return Assembly.LoadFrom(p)
        return None

    AppDomain.CurrentDomain.AssemblyResolve += ResolveEventHandler(_resolve)
    _RUNTIME_STATE["resolver"] = True


# ─────────────────────────────────────────────────────────────────────────────
# small helpers for "try several API spellings"
# ─────────────────────────────────────────────────────────────────────────────

def _unwrap(obj: Any) -> Any:
    """Return the concrete .NET object behind an interface wrapper."""
    if obj is None:
        return None
    impl = getattr(obj, "__implementation__", None)
    if impl is not None:
        return impl
    try:
        typed = obj.GetAsObject()
        if typed is not None:
            return typed
    except Exception:
        pass
    return obj


def _first_ok(label: str, *getters: Callable[[], Any]) -> Any:
    last: Optional[Exception] = None
    for g in getters:
        try:
            v = g()
            if v is not None:
                return v
        except Exception as exc:  # noqa: BLE001
            last = exc
    raise DWSIMInterfaceError(f"Could not read {label}: {last}")


def _do_first(label: str, *setters: Callable[[], Any]) -> None:
    last: Optional[Exception] = None
    for s in setters:
        try:
            r = s()
            if r is False:          # SetPropertyValue returns bool
                continue
            return
        except Exception as exc:  # noqa: BLE001
            last = exc
    raise DWSIMInterfaceError(f"Could not set {label}: {last}")


def _set_enum(obj: Any, attr: str, member: str) -> None:
    """Set an enum-typed member from its *name*, without knowing the namespace."""
    from System import Enum  # type: ignore[import]
    current = getattr(obj, attr)
    setattr(obj, attr, Enum.Parse(current.GetType(), member, True))


# ─────────────────────────────────────────────────────────────────────────────
# Interface
# ─────────────────────────────────────────────────────────────────────────────

class DWSIMInterface:
    """
    Context-manager wrapper around DWSIM Automation (Automation3).

    Usage::

        with DWSIMInterface(cfg.DWSIM_INSTALL_PATH) as dwsim:
            dwsim.load_simulation(cfg.SIMULATION_FILE)
            dwsim.set_stream_conditions("Feed", molar_flow=100, temperature=30,
                                        pressure=1.5,
                                        composition={"Ethanol": .1, "Water": .9})
            dwsim.set_column_parameters("SCOL-1", light_key="Ethanol", ...)
            dwsim.run_simulation()
            dwsim.get_stream_property("Top", "MassFlow")     # kg/s
    """

    def __init__(self, install_path: str, runtime: Optional[str] = None,
                 dotnet_version: Optional[str] = None) -> None:
        self.install_path = install_path
        self._automation = None
        self._flowsheet = None
        self._loaded_file: Optional[str] = None
        self._compounds_cache: Optional[List[str]] = None
        if runtime is None or dotnet_version is None:
            try:
                import config as _cfg  # type: ignore[import]
                runtime = runtime or getattr(_cfg, "DWSIM_DOTNET_RUNTIME", "auto")
                dotnet_version = dotnet_version or getattr(_cfg, "DWSIM_DOTNET_VERSION", "10.0.0")
            except ImportError:
                runtime, dotnet_version = runtime or "auto", dotnet_version or "10.0.0"
        self.runtime = runtime
        self.dotnet_version = dotnet_version
        self._init_dotnet()

    # ── initialisation ───────────────────────────────────────────────────────
    def _init_dotnet(self) -> None:
        if not os.path.isdir(self.install_path):
            raise DWSIMInterfaceError(
                f"DWSIM installation directory not found: {self.install_path!r}. "
                "Set DWSIM_INSTALL_PATH (env var or Simulation/config.py)."
            )
        if not os.path.isfile(os.path.join(self.install_path, "DWSIM.Automation.dll")):
            raise DWSIMInterfaceError(
                f"DWSIM.Automation.dll not found in {self.install_path!r}."
            )

        self.runtime = load_dotnet_runtime(self.install_path, self.runtime,
                                           self.dotnet_version)
        import clr  # noqa: F401  (must come after pythonnet.load)

        search_dirs = [os.path.join(self.install_path, s) for s in _DWSIM_SUBFOLDERS]
        search_dirs = [d for d in search_dirs if os.path.isdir(d)]
        for d in search_dirs:
            if d not in sys.path:
                sys.path.append(d)
        if platform.system() == "Windows":
            os.environ["PATH"] = self.install_path + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(self.install_path)
                except OSError:
                    pass
            if self.runtime == "netfx":
                try:
                    import pythoncom  # type: ignore[import]
                    pythoncom.CoInitialize()
                except Exception:
                    pass

        _install_assembly_resolver(search_dirs)
        for dll in _DWSIM_DLLS:
            p = os.path.join(self.install_path, dll)
            if os.path.isfile(p):
                try:
                    clr.AddReference(p)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("AddReference(%s) skipped: %s", dll, exc)

        try:
            from System.IO import Directory  # type: ignore[import]
            Directory.SetCurrentDirectory(self.install_path)
        except Exception:
            pass

        try:
            from DWSIM.Automation import Automation3  # type: ignore[import]
            self._automation = Automation3()
        except Exception as exc3:
            try:
                from DWSIM.Automation import Automation2  # type: ignore[import]
                self._automation = Automation2()
            except Exception:
                raise DWSIMInterfaceError(
                    f"Could not create DWSIM Automation object ({self.runtime}): {exc3}"
                ) from exc3
        logger.info("DWSIM automation ready (%s runtime).", self.runtime)

    # ── lifecycle ────────────────────────────────────────────────────────────
    def load_simulation(self, file_path: str) -> Any:
        if not os.path.isfile(file_path):
            raise DWSIMInterfaceError(f"Simulation file not found: {file_path!r}")
        try:
            self._flowsheet = self._automation.LoadFlowsheet(file_path)
        except Exception as exc:
            raise DWSIMInterfaceError(f"Failed to load {file_path!r}: {exc}") from exc
        self._loaded_file = file_path
        self._compounds_cache = None
        return self._flowsheet

    def run_simulation(self) -> None:
        """Solve the flowsheet.  Raises if DWSIM reports any error."""
        self._require_loaded()
        try:
            errors = self._automation.CalculateFlowsheet2(self._flowsheet)
        except Exception as exc:
            raise DWSIMInterfaceError(f"Simulation run failed: {exc}") from exc
        if errors is None:
            return
        try:
            n = int(errors.Count)
        except Exception:
            try:
                n = len(errors)
            except Exception:
                n = 0
        if n:
            msgs = []
            for e in errors:
                msgs.append(str(getattr(e, "Message", e)))
            raise DWSIMInterfaceError("DWSIM solver errors: " + " | ".join(msgs))

    def save_simulation(self, file_path: str) -> None:
        self._require_loaded()
        self._automation.SaveFlowsheet(self._flowsheet, file_path, True)

    def close_simulation(self) -> None:
        if self._flowsheet is not None:
            try:
                self._automation.CloseFlowsheet(self._flowsheet)
            except Exception:  # noqa: BLE001  (not available in every version)
                pass
            finally:
                self._flowsheet = None
                self._loaded_file = None

    def __enter__(self) -> "DWSIMInterface":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close_simulation()

    # ── object access / diagnostics ──────────────────────────────────────────
    def get_object(self, name: str) -> Any:
        """Concrete .NET object for the flowsheet item tagged *name*."""
        self._require_loaded()
        obj = None
        try:
            obj = self._flowsheet.GetFlowsheetSimulationObject(name)
        except Exception:
            obj = None
        if obj is None:
            for o in self._iter_objects():
                if self._tag(o) == name:
                    obj = o
                    break
        if obj is None:
            raise DWSIMInterfaceError(
                f"Object {name!r} was not found in the flowsheet. "
                f"Available: {[t for t, _ in self.list_objects()]}"
            )
        return _unwrap(obj)

    def _iter_objects(self) -> Iterable[Any]:
        try:
            return list(self._flowsheet.SimulationObjects.Values)
        except Exception:
            return []

    @staticmethod
    def _tag(o: Any) -> str:
        try:
            return str(o.GraphicObject.Tag)
        except Exception:
            return ""

    def list_objects(self) -> List[tuple]:
        """[(tag, .NET type name), ...] — handy to check flowsheet tags."""
        self._require_loaded()
        out = []
        for o in self._iter_objects():
            u = _unwrap(o)
            try:
                tname = str(u.GetType().Name)
            except Exception:
                tname = type(u).__name__
            out.append((self._tag(o), tname))
        return out

    def list_properties(self, name: str) -> List[str]:
        """Property IDs accepted by GetPropertyValue / SetPropertyValue."""
        obj = self.get_object(name)
        try:
            from DWSIM.Interfaces.Enums import PropertyType  # type: ignore[import]
            return [str(p) for p in obj.GetProperties(PropertyType.ALL)]
        except Exception as exc:
            raise DWSIMInterfaceError(f"GetProperties failed on {name!r}: {exc}") from exc

    def get_object_attribute(self, name: str, attr: str) -> Any:
        return getattr(self.get_object(name), attr)

    def set_object_attribute(self, name: str, attr: str, value: Any) -> None:
        setattr(self.get_object(name), attr, value)

    # ── streams: readers ─────────────────────────────────────────────────────
    def get_stream_property(self, stream_name: str, property_name: str,
                            component: Optional[str] = None) -> float:
        """MassFlow kg/s | MolarFlow mol/s | Temperature K | Pressure Pa |
        MassFraction / MoleFraction (need *component*) | CompoundMassFlow kg/s."""
        s = self.get_object(stream_name)
        ph = lambda: s.Phases[0]  # noqa: E731
        label = f"{property_name} of {stream_name!r}"
        if property_name == "MassFlow":
            return float(_first_ok(label, lambda: s.GetMassFlow(),
                                   lambda: ph().Properties.massflow,
                                   lambda: s.GetPropertyValue("PROP_MS_2", None)))
        if property_name == "MolarFlow":
            return float(_first_ok(label, lambda: s.GetMolarFlow(),
                                   lambda: ph().Properties.molarflow,
                                   lambda: s.GetPropertyValue("PROP_MS_3", None)))
        if property_name == "Temperature":
            return float(_first_ok(label, lambda: s.GetTemperature(),
                                   lambda: ph().Properties.temperature,
                                   lambda: s.GetPropertyValue("PROP_MS_0", None)))
        if property_name == "Pressure":
            return float(_first_ok(label, lambda: s.GetPressure(),
                                   lambda: ph().Properties.pressure,
                                   lambda: s.GetPropertyValue("PROP_MS_1", None)))
        if property_name in ("MassFraction", "MoleFraction", "CompoundMassFlow"):
            if component is None:
                raise DWSIMInterfaceError(f"'component' required for {property_name}.")
            if property_name == "MoleFraction":
                return float(_first_ok(label, lambda: ph().Compounds[component].MoleFraction,
                                       lambda: s.GetPropertyValue(f"PROP_MS_102/{component}", None)))
            if property_name == "MassFraction":
                return float(_first_ok(label, lambda: ph().Compounds[component].MassFraction,
                                       lambda: s.GetPropertyValue(f"PROP_MS_103/{component}", None)))
            return float(_first_ok(label, lambda: ph().Compounds[component].MassFlow,
                                   lambda: s.GetPropertyValue(f"PROP_MS_105/{component}", None)))
        raise DWSIMInterfaceError(f"Unknown stream property: {property_name!r}")

    # ── streams: setters (engineering units) ─────────────────────────────────
    def set_stream_molar_flow(self, stream_name: str, molar_flow_kmolh: float) -> None:
        s, v = self.get_object(stream_name), molar_flow_kmolh * _KMOLH_TO_MOLS
        _do_first(f"molar flow of {stream_name!r}",
                  lambda: s.SetMolarFlow(v),
                  lambda: s.SetPropertyValue("PROP_MS_3", v, None))

    def set_stream_mass_flow(self, stream_name: str, mass_flow_kgh: float) -> None:
        s, v = self.get_object(stream_name), mass_flow_kgh * _KGH_TO_KGS
        _do_first(f"mass flow of {stream_name!r}",
                  lambda: s.SetMassFlow(v),
                  lambda: s.SetPropertyValue("PROP_MS_2", v, None))

    def set_stream_temperature(self, stream_name: str, temperature_celsius: float) -> None:
        s, v = self.get_object(stream_name), temperature_celsius + _CELSIUS_TO_K
        _do_first(f"temperature of {stream_name!r}",
                  lambda: s.SetTemperature(v),
                  lambda: s.SetPropertyValue("PROP_MS_0", v, None))

    def set_stream_pressure(self, stream_name: str, pressure_bar: float) -> None:
        s, v = self.get_object(stream_name), pressure_bar * _BAR_TO_PA
        _do_first(f"pressure of {stream_name!r}",
                  lambda: s.SetPressure(v),
                  lambda: s.SetPropertyValue("PROP_MS_1", v, None))

    def set_stream_composition(self, stream_name: str,
                               composition_dict: Dict[str, float],
                               basis: str = "mole") -> None:
        """Overall composition (mole or mass fractions, auto-normalised).
        Compounds not listed are set to zero."""
        s = self.get_object(stream_name)
        frac = self.validate_composition(composition_dict)
        names = [str(k) for k in s.Phases[0].Compounds.Keys]
        full = {n: frac.get(n, 0.0) for n in names}

        def _via_method():
            if basis != "mole":
                raise AttributeError("mass basis")
            from System import Array, Double  # type: ignore[import]
            s.SetOverallComposition(Array[Double]([full[n] for n in names]))

        def _via_fields():
            attr = "MoleFraction" if basis == "mole" else "MassFraction"
            for n, x in full.items():
                setattr(s.Phases[0].Compounds[n], attr, x)
            if basis == "mole":
                s.CalcOverallCompMassFractions()
            else:
                s.CalcOverallCompMoleFractions()

        _do_first(f"composition of {stream_name!r}", _via_method, _via_fields)

    def set_stream_conditions(self, stream_name: str,
                              molar_flow: Optional[float] = None,
                              temperature: Optional[float] = None,
                              pressure: Optional[float] = None,
                              composition: Optional[Dict[str, float]] = None,
                              mass_flow: Optional[float] = None) -> None:
        """molar_flow kmol/h | mass_flow kg/h | temperature °C | pressure bar."""
        if temperature is not None:
            self.set_stream_temperature(stream_name, temperature)
        if pressure is not None:
            self.set_stream_pressure(stream_name, pressure)
        if composition is not None:
            self.set_stream_composition(stream_name, composition)
        if molar_flow is not None:
            self.set_stream_molar_flow(stream_name, molar_flow)
        if mass_flow is not None:
            self.set_stream_mass_flow(stream_name, mass_flow)

    # ── generic equipment reader (backwards-compatible names) ────────────────
    _SC_MAP = {   # name -> (property ID, field)
        "RefluxRatio": ("PROP_SC_0", "m_refluxratio"),
        "HKMoleFractionInDistillate": ("PROP_SC_1", "m_heavykeymolarfrac"),
        "LKMoleFractionInBottoms": ("PROP_SC_2", "m_lightkeymolarfrac"),
        "CondenserPressure": ("PROP_SC_3", "m_condenserpressure"),      # Pa
        "ReboilerPressure": ("PROP_SC_4", "m_boilerpressure"),          # Pa
        "MinimumRefluxRatio": ("PROP_SC_5", "m_Rmin"),
        "MinimumNumberOfStages": ("PROP_SC_6", "m_Nmin"),
        "FeedStage": ("PROP_SC_7", "ofs"),
        "StrippingLiquidFlow": ("PROP_SC_8", "L_"),                     # mol/s
        "RectifyingLiquidFlow": ("PROP_SC_9", "L"),                     # mol/s
        "StrippingVaporFlow": ("PROP_SC_10", "V_"),                     # mol/s
        "RectifyingVaporFlow": ("PROP_SC_11", "V"),                     # mol/s
        "DutyCondenser": ("PROP_SC_12", "m_Qc"),                        # kW
        "DutyReboiler": ("PROP_SC_13", "m_Qb"),                         # kW
        "NumberOfStages": ("PROP_SC_14", "m_N"),
        "EstimatedHeight": ("Estimated Height", "EstimatedHeight"),     # m
        "EstimatedDiameter": ("Estimated Diameter", "EstimatedDiameter"),
        "StageHeight": ("Stage Height", "StageHeight"),
    }

    def get_equipment_property(self, equipment_name: str, property_name: str) -> float:
        """Scalar from a unit operation or energy stream.

        ``"Duty"`` reads an energy stream (kW).  Shortcut-column names are listed
        in ``_SC_MAP``.  Any other string is tried as a property ID and then as
        a .NET member name (e.g. ``"Result_P_gL"`` on the Bioreactor).
        """
        obj = self.get_object(equipment_name)
        label = f"{property_name} of {equipment_name!r}"
        if property_name == "Duty":
            return float(_first_ok(label, lambda: obj.EnergyFlow,
                                   lambda: obj.GetPropertyValue("PROP_ES_0", None)))
        if property_name in self._SC_MAP:
            pid, field = self._SC_MAP[property_name]
            return float(_first_ok(label, lambda: obj.GetPropertyValue(pid, None),
                                   lambda: getattr(obj, field)))
        return float(_first_ok(label, lambda: getattr(obj, property_name),
                               lambda: obj.GetPropertyValue(property_name, None)))

    # ── shortcut column ──────────────────────────────────────────────────────
    def set_column_parameters(self, column_name: str,
                              light_key: Optional[str] = None,
                              heavy_key: Optional[str] = None,
                              lk_bottoms: Optional[float] = None,
                              hk_distillate: Optional[float] = None,
                              reflux_ratio: Optional[float] = None,
                              condenser_pressure_bar: Optional[float] = None,
                              reboiler_pressure_bar: Optional[float] = None,
                              condenser_type: Optional[str] = None,
                              stage_height_m: Optional[float] = None) -> None:
        """Write shortcut-column specs (fields first, property IDs as fallback)."""
        c = self.get_object(column_name)
        lbl = lambda p: f"{p} on {column_name!r}"  # noqa: E731

        if light_key is not None:
            self._validate_compound_name(light_key)
            _do_first(lbl("light key"), lambda: setattr(c, "m_lightkey", light_key))
        if heavy_key is not None:
            self._validate_compound_name(heavy_key)
            _do_first(lbl("heavy key"), lambda: setattr(c, "m_heavykey", heavy_key))
        if lk_bottoms is not None:
            self._validate_mole_fraction(lk_bottoms, "lk_bottoms")
            _do_first(lbl("LK fraction"),
                      lambda: setattr(c, "m_lightkeymolarfrac", float(lk_bottoms)),
                      lambda: c.SetPropertyValue("PROP_SC_2", float(lk_bottoms), None))
        if hk_distillate is not None:
            self._validate_mole_fraction(hk_distillate, "hk_distillate")
            _do_first(lbl("HK fraction"),
                      lambda: setattr(c, "m_heavykeymolarfrac", float(hk_distillate)),
                      lambda: c.SetPropertyValue("PROP_SC_1", float(hk_distillate), None))
        if reflux_ratio is not None:
            if reflux_ratio <= 0:
                raise DWSIMInterfaceError(f"reflux_ratio must be > 0 (got {reflux_ratio}).")
            _do_first(lbl("reflux ratio"),
                      lambda: setattr(c, "m_refluxratio", float(reflux_ratio)),
                      lambda: c.SetPropertyValue("PROP_SC_0", float(reflux_ratio), None))
        if condenser_pressure_bar is not None:
            v = condenser_pressure_bar * _BAR_TO_PA
            _do_first(lbl("condenser pressure"),
                      lambda: setattr(c, "m_condenserpressure", v),
                      lambda: c.SetPropertyValue("PROP_SC_3", v, None))
        if reboiler_pressure_bar is not None:
            v = reboiler_pressure_bar * _BAR_TO_PA
            _do_first(lbl("reboiler pressure"),
                      lambda: setattr(c, "m_boilerpressure", v),
                      lambda: c.SetPropertyValue("PROP_SC_4", v, None))
        if condenser_type is not None:
            member = "PartialCond" if condenser_type.lower().startswith("p") else "TotalCond"
            _do_first(lbl("condenser type"), lambda: _set_enum(c, "condtype", member))
        if stage_height_m is not None:
            _do_first(lbl("stage height"),
                      lambda: setattr(c, "StageHeight", float(stage_height_m)),
                      lambda: c.SetPropertyValue("Stage Height", float(stage_height_m), None))

    def set_column_reflux_ratio(self, column_name: str, reflux_ratio: float) -> None:
        self.set_column_parameters(column_name, reflux_ratio=reflux_ratio)

    def get_column_results(self, column_name: str) -> Dict[str, Optional[float]]:
        """All shortcut-column results in one dict (None when unavailable)."""
        out: Dict[str, Optional[float]] = {}
        for key in ("RefluxRatio", "MinimumRefluxRatio", "MinimumNumberOfStages",
                    "NumberOfStages", "FeedStage", "DutyCondenser", "DutyReboiler",
                    "RectifyingVaporFlow", "RectifyingLiquidFlow",
                    "StrippingVaporFlow", "EstimatedHeight", "EstimatedDiameter"):
            try:
                out[key] = self.get_equipment_property(column_name, key)
            except DWSIMInterfaceError:
                out[key] = None
        return out

    # ── DWSIM 10 Bioreactor ──────────────────────────────────────────────────
    _BIO_ATTRS = {   # python kwarg -> Reactor_BioReactor member
        "volume_m3": "Volume",
        "batch_duration_s": "BatchDuration",
        "aerobic": "IsAerobic",
        "mu_max_h": "MuMax_h",
        "ks_gL": "Ks_gL",
        "ki_gL": "Ki_gL",
        "moser_n": "MoserN",
        "yxs": "YieldXS",
        "yps": "YieldPS",
        "ms": "Maintenance_gSg_cellh",
        "kd_h": "DeathRate_h",
        "kla_h": "KLa_h",
        "biomass": "BiomassCompound",
        "substrate": "SubstrateCompound",
        "product": "ProductCompound",
        "co2": "CO2Compound",
        "oxygen": "OxygenCompound",
        "nsource": "NitrogenSourceCompound",
        "water": "WaterCompound",
    }
    _BIO_ENUMS = {"mode": "OperatingMode", "kinetic_model": "KineticModel",
                  "thermal_mode": "ThermalMode"}
    BIO_RESULTS = {
        "X_gL": "Result_X_gL", "S_gL": "Result_S_gL", "P_gL": "Result_P_gL",
        "mu_h": "Result_Mu_h", "OUR_gLh": "Result_OUR_gLh", "CER_gLh": "Result_CER_gLh",
        "RQ": "Result_RQ", "Q_met_kW": "Result_Q_metabolic_kW",
        "Q_duty_kW": "Result_Q_duty_kW", "T_out_K": "Result_OutletTemperature_K",
    }

    def set_bioreactor_parameters(self, reactor_name: str, **kwargs: Any) -> None:
        """Keyword args: mode ("Continuous"|"Batch"|"FedBatch"), kinetic_model
        ("Monod"|"Contois"|"Moser"|"Haldane"|"UserScript"), thermal_mode
        ("Isothermal"|"Adiabatic"|"DefinedOutletTemperature") and every key of
        ``_BIO_ATTRS``.  Units: m3, s, 1/h, g/L, g/g, g/g/h."""
        r = self.get_object(reactor_name)
        for key, value in kwargs.items():
            if value is None:
                continue
            if key in self._BIO_ENUMS:
                attr = self._BIO_ENUMS[key]
                _do_first(f"{attr} on {reactor_name!r}",
                          lambda a=attr, v=value: _set_enum(r, a, str(v)),
                          lambda a=attr, v=value: _set_enum(r, a, str(v).replace("-", "")))
            elif key in self._BIO_ATTRS:
                attr = self._BIO_ATTRS[key]
                if isinstance(value, str):
                    self._validate_compound_name(value)
                    v2: Any = value
                elif isinstance(value, bool):
                    v2 = value
                else:
                    v2 = float(value)
                _do_first(f"{attr} on {reactor_name!r}",
                          lambda a=attr, v=v2: setattr(r, a, v))
            else:
                raise DWSIMInterfaceError(f"Unknown bioreactor parameter {key!r}")

    def get_bioreactor_results(self, reactor_name: str) -> Dict[str, Optional[float]]:
        r = self.get_object(reactor_name)
        out: Dict[str, Optional[float]] = {}
        for key, attr in self.BIO_RESULTS.items():
            try:
                out[key] = float(getattr(r, attr))
            except Exception:
                out[key] = None
        return out

    # ── compounds ────────────────────────────────────────────────────────────
    def get_available_compounds(self) -> List[str]:
        self._require_loaded()
        if self._compounds_cache is None:
            try:
                self._compounds_cache = [str(k) for k in self._flowsheet.SelectedCompounds.Keys]
            except Exception as exc:
                raise DWSIMInterfaceError(f"Could not retrieve compound list: {exc}") from exc
        return self._compounds_cache

    def validate_composition(self, composition_dict: Dict[str, float]) -> Dict[str, float]:
        if not composition_dict:
            raise DWSIMInterfaceError("composition_dict must not be empty.")
        available = self.get_available_compounds()
        unknown = [c for c in composition_dict if c not in available]
        if unknown:
            raise DWSIMInterfaceError(f"Unknown compound(s) {unknown!r}. Available: {available!r}.")
        if any(v < 0 for v in composition_dict.values()):
            raise DWSIMInterfaceError("Fractions must be non-negative.")
        total = sum(composition_dict.values())
        if total == 0:
            raise DWSIMInterfaceError("Sum of fractions is zero.")
        return {c: v / total for c, v in composition_dict.items()}

    # ── private ──────────────────────────────────────────────────────────────
    def _require_loaded(self) -> None:
        if self._flowsheet is None:
            raise DWSIMInterfaceError("No simulation loaded. Call load_simulation() first.")

    @staticmethod
    def _validate_mole_fraction(value: float, name: str) -> None:
        if not 0.0 <= value <= 1.0:
            raise DWSIMInterfaceError(f"{name} must be in [0, 1] (got {value}).")

    def _validate_compound_name(self, compound_name: str) -> None:
        available = self.get_available_compounds()
        if compound_name not in available:
            raise DWSIMInterfaceError(
                f"Unknown compound {compound_name!r}. Available: {available!r}."
            )
