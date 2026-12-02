"""
Unit tests for dwsim_interface.py and dwsim_data_generator.py.

These tests use mocking so they run without a real DWSIM installation.
Run with:  python -m pytest Simulation/test_dwsim_interface.py -v
"""
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

# Ensure the Simulation directory is on sys.path so bare imports work
_SIM_DIR = os.path.dirname(os.path.abspath(__file__))
if _SIM_DIR not in sys.path:
    sys.path.insert(0, _SIM_DIR)

from dwsim_interface import DWSIMInterface, DWSIMInterfaceError  # noqa: E402

# Conversion constant mirroring dwsim_interface._KMOLH_TO_MOLS (used in assertions)
_KMOLH_TO_MOLS = 1000.0 / 3600.0


# ---------------------------------------------------------------------------
# Fake DWSIM objects (only real DWSIM member names)
# ---------------------------------------------------------------------------

class _Compounds(dict):
    """dict that also exposes .Keys like the .NET Dictionary."""
    @property
    def Keys(self):
        return list(self.keys())


class _Obj:
    """Plain attribute bag."""
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _FakeStream:
    """Subset of DWSIM MaterialStream."""

    def __init__(self, massflow=10000.0 / 3600, temperature=350.0, pressure=101325.0,
                 molarflow=1.0, ethanol_mole_frac=0.80, water_mole_frac=0.20):
        props = _Obj(massflow=massflow, temperature=temperature,
                     pressure=pressure, molarflow=molarflow)
        comps = _Compounds(
            Ethanol=_Obj(MoleFraction=ethanol_mole_frac, MassFraction=ethanol_mole_frac,
                         MassFlow=0.0),
            Water=_Obj(MoleFraction=water_mole_frac, MassFraction=water_mole_frac,
                       MassFlow=0.0),
        )
        self.Phases = {0: _Obj(Properties=props, Compounds=comps)}
        self.mass_fractions_recalculated = False

    # setters / getters that exist on the real MaterialStream (SI units)
    def SetMassFlow(self, v):
        self.Phases[0].Properties.massflow = v

    def SetMolarFlow(self, v):
        self.Phases[0].Properties.molarflow = v

    def SetTemperature(self, v):
        self.Phases[0].Properties.temperature = v

    def SetPressure(self, v):
        self.Phases[0].Properties.pressure = v

    def GetMassFlow(self):
        return self.Phases[0].Properties.massflow

    def GetMolarFlow(self):
        return self.Phases[0].Properties.molarflow

    def GetTemperature(self):
        return self.Phases[0].Properties.temperature

    def GetPressure(self):
        return self.Phases[0].Properties.pressure

    def CalcOverallCompMassFractions(self):
        self.mass_fractions_recalculated = True

    def CalcOverallCompMoleFractions(self):
        pass


class _FakeColumn:
    """Subset of DWSIM ShortcutColumn: public fields + PROP_SC_* IDs."""

    _IDS = {"PROP_SC_0": "m_refluxratio", "PROP_SC_5": "m_Rmin", "PROP_SC_6": "m_Nmin",
            "PROP_SC_7": "ofs", "PROP_SC_12": "m_Qc", "PROP_SC_13": "m_Qb",
            "PROP_SC_14": "m_N"}

    def __init__(self, condenser_duty=-1207.87, reboiler_duty=1524.29, reflux_ratio=3.5,
                 n_stages=20.0, light_key="Ethanol", heavy_key="Water",
                 lk_bottoms=0.05, hk_distillate=0.1):
        self.m_Qc = condenser_duty          # kW
        self.m_Qb = reboiler_duty           # kW
        self.m_refluxratio = reflux_ratio
        self.m_N = n_stages
        self.m_Nmin = 10.3
        self.m_Rmin = 1.33
        self.ofs = 9.0
        self.m_lightkey = light_key
        self.m_heavykey = heavy_key
        self.m_lightkeymolarfrac = lk_bottoms
        self.m_heavykeymolarfrac = hk_distillate
        self.m_condenserpressure = 101325.0
        self.m_boilerpressure = 101325.0
        self.StageHeight = 0.6

    def GetPropertyValue(self, prop_id, su=None):
        if prop_id in self._IDS:
            return getattr(self, self._IDS[prop_id])
        raise KeyError(prop_id)


class _FakeEnergyStream:
    def __init__(self, energy_flow=1207.87):   # kW
        self.EnergyFlow = energy_flow


class _FakeBioReactor:
    """Subset of DWSIM 10 Reactor_BioReactor."""

    def __init__(self):
        self.Volume = 1.0
        self.MuMax_h = 0.4
        self.Ks_gL = 0.5
        self.YieldXS = 0.5
        self.YieldPS = 0.0
        self.IsAerobic = True
        self.SubstrateCompound = ""
        self.Result_X_gL, self.Result_S_gL, self.Result_P_gL = 9.5, 0.09, 44.2
        self.Result_Mu_h, self.Result_Q_duty_kW = 0.072, 0.0


class _Errors(list):
    """Mimics the .NET List<Exception> returned by CalculateFlowsheet2."""
    @property
    def Count(self):
        return len(self)


def _make_automation_mock(flowsheet_objects: dict):
    flowsheet = MagicMock()
    flowsheet.GetFlowsheetSimulationObject.side_effect = lambda name: flowsheet_objects.get(name)
    flowsheet.SimulationObjects.Values = []
    flowsheet.SelectedCompounds.Keys = ["Ethanol", "Water"]

    automation = MagicMock()
    automation.LoadFlowsheet.return_value = flowsheet
    automation.CalculateFlowsheet2.return_value = _Errors()   # empty list = success
    automation.CloseFlowsheet.return_value = None
    return automation, flowsheet


# ---------------------------------------------------------------------------
# Tests for DWSIMInterface
# ---------------------------------------------------------------------------

class TestDWSIMInterface(unittest.TestCase):

    def _build_interface(self, flowsheet_objects=None, loaded=True):
        """DWSIMInterface without starting .NET.  Returns (iface, automation, flowsheet)."""
        automation, flowsheet = _make_automation_mock(flowsheet_objects or {})
        iface = DWSIMInterface.__new__(DWSIMInterface)
        iface.install_path = r"C:\DWSIM"
        iface.runtime, iface.dotnet_version = "coreclr", "10.0.0"
        iface._automation = automation
        iface._flowsheet = flowsheet if loaded else None
        iface._loaded_file = None
        iface._compounds_cache = None
        return iface, automation, flowsheet

    # ── load_simulation ─────────────────────────────────────────────────────
    def test_load_simulation_success(self):
        iface, automation, _ = self._build_interface(loaded=False)
        with patch("os.path.isfile", return_value=True):
            fs = iface.load_simulation("ethanol.dwxmz")
        automation.LoadFlowsheet.assert_called_once_with("ethanol.dwxmz")
        self.assertIsNotNone(fs)

    def test_load_simulation_file_missing(self):
        iface, _, _ = self._build_interface(loaded=False)
        with patch("os.path.isfile", return_value=False):
            with self.assertRaises(DWSIMInterfaceError):
                iface.load_simulation("missing.dwxmz")

    # ── run_simulation ──────────────────────────────────────────────────────
    def test_run_simulation_success_empty_error_list(self):
        """CalculateFlowsheet2 returns an EMPTY list on success (old code raised here)."""
        iface, automation, flowsheet = self._build_interface()
        iface.run_simulation()
        automation.CalculateFlowsheet2.assert_called_once_with(flowsheet)

    def test_run_simulation_reports_solver_errors(self):
        iface, automation, _ = self._build_interface()
        automation.CalculateFlowsheet2.return_value = _Errors([Exception("did not converge")])
        with self.assertRaises(DWSIMInterfaceError) as ctx:
            iface.run_simulation()
        self.assertIn("did not converge", str(ctx.exception))

    def test_run_simulation_no_flowsheet(self):
        iface, _, _ = self._build_interface(loaded=False)
        with self.assertRaises(DWSIMInterfaceError):
            iface.run_simulation()

    # ── get_stream_property ─────────────────────────────────────────────────
    def test_get_stream_massflow(self):
        iface, _, _ = self._build_interface({"Feed": _FakeStream(massflow=2.5)})
        self.assertAlmostEqual(iface.get_stream_property("Feed", "MassFlow"), 2.5)

    def test_get_stream_temperature(self):
        iface, _, _ = self._build_interface({"Feed": _FakeStream(temperature=370.0)})
        self.assertAlmostEqual(iface.get_stream_property("Feed", "Temperature"), 370.0)

    def test_get_stream_molefraction_with_component(self):
        iface, _, _ = self._build_interface({"Top": _FakeStream(ethanol_mole_frac=0.85)})
        self.assertAlmostEqual(
            iface.get_stream_property("Top", "MoleFraction", component="Ethanol"), 0.85)

    def test_get_stream_molefraction_missing_component(self):
        iface, _, _ = self._build_interface({"Top": _FakeStream()})
        with self.assertRaises(DWSIMInterfaceError):
            iface.get_stream_property("Top", "MoleFraction")

    def test_get_stream_unknown_property(self):
        iface, _, _ = self._build_interface({"Feed": _FakeStream()})
        with self.assertRaises(DWSIMInterfaceError):
            iface.get_stream_property("Feed", "InvalidProp")

    def test_get_stream_not_found(self):
        iface, _, _ = self._build_interface({})
        with self.assertRaises(DWSIMInterfaceError):
            iface.get_stream_property("NonExistent", "MassFlow")

    # ── get_equipment_property ──────────────────────────────────────────────
    def test_get_equipment_condenser_duty_kw(self):
        iface, _, _ = self._build_interface({"SCOL-1": _FakeColumn(condenser_duty=-1200.0)})
        self.assertAlmostEqual(iface.get_equipment_property("SCOL-1", "DutyCondenser"), -1200.0)

    def test_get_equipment_reflux_ratio(self):
        iface, _, _ = self._build_interface({"SCOL-1": _FakeColumn(reflux_ratio=4.0)})
        self.assertAlmostEqual(iface.get_equipment_property("SCOL-1", "RefluxRatio"), 4.0)

    def test_get_equipment_field_fallback(self):
        """Properties without a PROP_SC id are read from the public field."""
        iface, _, _ = self._build_interface({"SCOL-1": _FakeColumn()})
        self.assertAlmostEqual(iface.get_equipment_property("SCOL-1", "StageHeight"), 0.6)

    def test_get_energy_stream_duty_kw(self):
        iface, _, _ = self._build_interface({"R_cond": _FakeEnergyStream(1207.87)})
        self.assertAlmostEqual(iface.get_equipment_property("R_cond", "Duty"), 1207.87)

    def test_get_equipment_unknown_property(self):
        iface, _, _ = self._build_interface({"SCOL-1": _FakeColumn()})
        with self.assertRaises(DWSIMInterfaceError):
            iface.get_equipment_property("SCOL-1", "UnknownProp")

    def test_get_column_results(self):
        iface, _, _ = self._build_interface({"SCOL-1": _FakeColumn(n_stages=18.7)})
        res = iface.get_column_results("SCOL-1")
        self.assertAlmostEqual(res["NumberOfStages"], 18.7)
        self.assertAlmostEqual(res["MinimumRefluxRatio"], 1.33)
        self.assertIsNone(res["EstimatedHeight"])       # not in the fake → None

    # ── stream setters (engineering units) ──────────────────────────────────
    def test_set_stream_mass_flow(self):
        feed = _FakeStream()
        iface, _, _ = self._build_interface({"Feed": feed})
        iface.set_stream_mass_flow("Feed", 10800.0)              # kg/h
        self.assertAlmostEqual(feed.Phases[0].Properties.massflow, 3.0)   # kg/s

    def test_set_stream_molar_flow(self):
        feed = _FakeStream()
        iface, _, _ = self._build_interface({"Feed": feed})
        iface.set_stream_molar_flow("Feed", 100.0)
        self.assertAlmostEqual(feed.Phases[0].Properties.molarflow, 100.0 * _KMOLH_TO_MOLS, places=5)

    def test_set_stream_temperature(self):
        feed = _FakeStream()
        iface, _, _ = self._build_interface({"Feed": feed})
        iface.set_stream_temperature("Feed", 30.0)
        self.assertAlmostEqual(feed.Phases[0].Properties.temperature, 303.15)

    def test_set_stream_pressure(self):
        feed = _FakeStream()
        iface, _, _ = self._build_interface({"Feed": feed})
        iface.set_stream_pressure("Feed", 10.0)
        self.assertAlmostEqual(feed.Phases[0].Properties.pressure, 1e6)

    def test_set_stream_composition(self):
        feed = _FakeStream()
        iface, _, _ = self._build_interface({"Feed": feed})
        iface.set_stream_composition("Feed", {"Ethanol": 0.1, "Water": 0.9})
        self.assertAlmostEqual(feed.Phases[0].Compounds["Ethanol"].MoleFraction, 0.1)
        self.assertAlmostEqual(feed.Phases[0].Compounds["Water"].MoleFraction, 0.9)
        self.assertTrue(feed.mass_fractions_recalculated)

    def test_set_stream_composition_normalization(self):
        feed = _FakeStream()
        iface, _, _ = self._build_interface({"Feed": feed})
        iface.set_stream_composition("Feed", {"Ethanol": 1.0, "Water": 1.0})
        self.assertAlmostEqual(feed.Phases[0].Compounds["Ethanol"].MoleFraction, 0.5)
        self.assertAlmostEqual(feed.Phases[0].Compounds["Water"].MoleFraction, 0.5)

    def test_set_stream_composition_invalid_compound(self):
        iface, _, _ = self._build_interface({"Feed": _FakeStream()})
        with self.assertRaises(DWSIMInterfaceError):
            iface.set_stream_composition("Feed", {"Methanol": 1.0})

    def test_set_stream_conditions_combined(self):
        feed = _FakeStream()
        iface, _, _ = self._build_interface({"Feed": feed})
        iface.set_stream_conditions("Feed", molar_flow=100.0, temperature=30.0, pressure=10.0,
                                    composition={"Ethanol": 0.1, "Water": 0.9})
        p = feed.Phases[0].Properties
        self.assertAlmostEqual(p.molarflow, 100.0 * _KMOLH_TO_MOLS, places=5)
        self.assertAlmostEqual(p.temperature, 303.15)
        self.assertAlmostEqual(p.pressure, 1e6)
        self.assertAlmostEqual(feed.Phases[0].Compounds["Ethanol"].MoleFraction, 0.1)

    def test_set_stream_conditions_partial(self):
        feed = _FakeStream(temperature=350.0, pressure=2e5)
        iface, _, _ = self._build_interface({"Feed": feed})
        iface.set_stream_conditions("Feed", temperature=25.0)
        self.assertAlmostEqual(feed.Phases[0].Properties.temperature, 298.15)
        self.assertAlmostEqual(feed.Phases[0].Properties.pressure, 2e5)   # untouched

    # ── shortcut column setters (real field names) ──────────────────────────
    def test_set_column_parameters_combined(self):
        col = _FakeColumn()
        iface, _, _ = self._build_interface({"SCOL-1": col})
        iface.set_column_parameters("SCOL-1", light_key="Ethanol", heavy_key="Water",
                                    lk_bottoms=0.05, hk_distillate=0.1, reflux_ratio=1.1,
                                    condenser_pressure_bar=1.013, reboiler_pressure_bar=1.1,
                                    stage_height_m=0.5)
        self.assertEqual(col.m_lightkey, "Ethanol")
        self.assertEqual(col.m_heavykey, "Water")
        self.assertAlmostEqual(col.m_lightkeymolarfrac, 0.05)
        self.assertAlmostEqual(col.m_heavykeymolarfrac, 0.1)
        self.assertAlmostEqual(col.m_refluxratio, 1.1)
        self.assertAlmostEqual(col.m_condenserpressure, 101300.0)
        self.assertAlmostEqual(col.m_boilerpressure, 110000.0)
        self.assertAlmostEqual(col.StageHeight, 0.5)

    def test_set_column_parameters_partial(self):
        col = _FakeColumn(reflux_ratio=3.5)
        iface, _, _ = self._build_interface({"SCOL-1": col})
        iface.set_column_parameters("SCOL-1", reflux_ratio=2.0)
        self.assertAlmostEqual(col.m_refluxratio, 2.0)
        self.assertEqual(col.m_lightkey, "Ethanol")                       # untouched

    def test_set_column_unknown_key_compound(self):
        iface, _, _ = self._build_interface({"SCOL-1": _FakeColumn()})
        with self.assertRaises(DWSIMInterfaceError):
            iface.set_column_parameters("SCOL-1", light_key="Acetone")
        with self.assertRaises(DWSIMInterfaceError):
            iface.set_column_parameters("SCOL-1", heavy_key="Acetone")

    def test_column_key_fractions_out_of_range(self):
        iface, _, _ = self._build_interface({"SCOL-1": _FakeColumn()})
        with self.assertRaises(DWSIMInterfaceError):
            iface.set_column_parameters("SCOL-1", lk_bottoms=1.5)
        with self.assertRaises(DWSIMInterfaceError):
            iface.set_column_parameters("SCOL-1", lk_bottoms=-0.1)
        with self.assertRaises(DWSIMInterfaceError):
            iface.set_column_parameters("SCOL-1", hk_distillate=2.0)

    def test_set_column_reflux_ratio(self):
        col = _FakeColumn()
        iface, _, _ = self._build_interface({"SCOL-1": col})
        iface.set_column_reflux_ratio("SCOL-1", 1.5)
        self.assertAlmostEqual(col.m_refluxratio, 1.5)

    def test_reflux_ratio_validation(self):
        iface, _, _ = self._build_interface({"SCOL-1": _FakeColumn()})
        with self.assertRaises(DWSIMInterfaceError):
            iface.set_column_reflux_ratio("SCOL-1", 0.0)
        with self.assertRaises(DWSIMInterfaceError):
            iface.set_column_reflux_ratio("SCOL-1", -1.0)

    # ── bioreactor (DWSIM 10) ───────────────────────────────────────────────
    def test_set_bioreactor_parameters(self):
        br = _FakeBioReactor()
        iface, _, flowsheet = self._build_interface({"BR-1": br})
        flowsheet.SelectedCompounds.Keys = ["Glucose", "Water"]
        iface.set_bioreactor_parameters("BR-1", volume_m3=50, mu_max_h=0.45, yxs=0.10,
                                        yps=0.45, aerobic=False, substrate="Glucose")
        self.assertEqual((br.Volume, br.MuMax_h, br.YieldXS, br.YieldPS), (50.0, 0.45, 0.10, 0.45))
        self.assertIs(br.IsAerobic, False)
        self.assertEqual(br.SubstrateCompound, "Glucose")

    def test_set_bioreactor_unknown_parameter(self):
        iface, _, _ = self._build_interface({"BR-1": _FakeBioReactor()})
        with self.assertRaises(DWSIMInterfaceError):
            iface.set_bioreactor_parameters("BR-1", not_a_param=1.0)

    def test_get_bioreactor_results(self):
        iface, _, _ = self._build_interface({"BR-1": _FakeBioReactor()})
        res = iface.get_bioreactor_results("BR-1")
        self.assertAlmostEqual(res["P_gL"], 44.2)
        self.assertAlmostEqual(res["S_gL"], 0.09)
        self.assertIsNone(res["RQ"])                    # not in the fake → None

    # ── close / context manager ─────────────────────────────────────────────
    def test_close_simulation(self):
        iface, automation, flowsheet = self._build_interface()
        iface._loaded_file = "ethanol.dwxmz"
        iface.close_simulation()
        automation.CloseFlowsheet.assert_called_once_with(flowsheet)
        self.assertIsNone(iface._flowsheet)

    def test_context_manager_calls_close(self):
        iface, automation, _ = self._build_interface()
        with iface:
            pass
        automation.CloseFlowsheet.assert_called_once()

    # ── compounds / composition ─────────────────────────────────────────────
    def test_get_available_compounds_returns_list(self):
        iface, _, _ = self._build_interface()
        self.assertEqual(iface.get_available_compounds(), ["Ethanol", "Water"])

    def test_get_available_compounds_uses_cache(self):
        iface, _, flowsheet = self._build_interface()
        iface.get_available_compounds()
        flowsheet.SelectedCompounds.Keys = ["Other"]
        self.assertEqual(iface.get_available_compounds(), ["Ethanol", "Water"])

    def test_get_available_compounds_no_flowsheet(self):
        iface, _, _ = self._build_interface(loaded=False)
        with self.assertRaises(DWSIMInterfaceError):
            iface.get_available_compounds()

    def test_validate_composition_normalizes(self):
        iface, _, _ = self._build_interface()
        result = iface.validate_composition({"Ethanol": 1.0, "Water": 3.0})
        self.assertAlmostEqual(result["Ethanol"], 0.25)
        self.assertAlmostEqual(result["Water"], 0.75)

    def test_validate_composition_errors(self):
        iface, _, _ = self._build_interface()
        for bad in ({"Methanol": 1.0}, {"Ethanol": -0.1, "Water": 1.1}, {},
                    {"Ethanol": 0.0, "Water": 0.0}):
            with self.assertRaises(DWSIMInterfaceError):
                iface.validate_composition(bad)


# ---------------------------------------------------------------------------
# Tests for dwsim_data_generator
# ---------------------------------------------------------------------------

class TestValidateDwsimInstallation(unittest.TestCase):

    def test_returns_false_when_directory_missing(self):
        import dwsim_data_generator
        with patch("os.path.isdir", return_value=False), \
             patch("os.path.isfile", return_value=False):
            valid, msg = dwsim_data_generator.validate_dwsim_installation()
        self.assertFalse(valid)
        self.assertIn("not found", msg.lower())

    def test_returns_false_when_pythonnet_missing(self):
        import dwsim_data_generator
        with patch("platform.system", return_value="Windows"), \
             patch("os.path.isdir", return_value=True), \
             patch("os.path.isfile", return_value=True), \
             patch("importlib.util.find_spec", return_value=None):
            valid, msg = dwsim_data_generator.validate_dwsim_installation()
        self.assertFalse(valid)
        self.assertIn("pythonnet", msg)

    def test_returns_true_when_all_ok(self):
        import dwsim_data_generator
        with patch("platform.system", return_value="Windows"), \
             patch("os.path.isdir", return_value=True), \
             patch("os.path.isfile", return_value=True), \
             patch("importlib.util.find_spec", return_value=object()):
            valid, msg = dwsim_data_generator.validate_dwsim_installation()
        self.assertTrue(valid)
        self.assertIn("OK", msg)

    def test_accepts_bioreactor_file(self):
        import config
        import dwsim_data_generator
        with patch("platform.system", return_value="Windows"), \
             patch("os.path.isdir", return_value=True), \
             patch("os.path.isfile", side_effect=lambda p: "fermenter" not in str(p)), \
             patch("importlib.util.find_spec", return_value=object()):
            valid, msg = dwsim_data_generator.validate_dwsim_installation(config.BIO_SIMULATION_FILE)
        self.assertFalse(valid)
        self.assertIn("fermenter", msg)


def _iface_context(obj):
    """Patch target so that `with DWSIMInterface(path) as dwsim` yields *obj*."""
    obj.__enter__ = MagicMock(return_value=obj)
    obj.__exit__ = MagicMock(return_value=False)
    return obj


class TestGenerateDwsimData(unittest.TestCase):

    def test_fallback_produces_correct_shape(self):
        import dwsim_data_generator
        iface_mock = _iface_context(MagicMock())
        iface_mock.run_simulation.side_effect = DWSIMInterfaceError("test error")
        with patch.object(dwsim_data_generator, "DWSIMInterface", return_value=iface_mock):
            df = dwsim_data_generator.generate_dwsim_data(n_points=5)
        self.assertEqual(len(df), 5)
        for col in ("Timestamp", "F_feed_raw", "F_top_raw", "F_bottom_raw",
                    "Q_cond_raw", "Q_reb_raw"):
            self.assertIn(col, df.columns)

    def test_feed_is_written_and_duties_are_kw(self):
        import config
        import dwsim_data_generator
        flows = {}
        iface_mock = _iface_context(MagicMock())
        iface_mock.set_stream_mass_flow.side_effect = lambda tag, v: flows.__setitem__(tag, v)
        iface_mock.get_stream_property.side_effect = (
            lambda tag, prop: {config.TAG_FEED: 1.0, config.TAG_TOP: 0.35,
                               config.TAG_BOTTOM: 0.65}[tag] * flows[config.TAG_FEED] / 3600)
        iface_mock.get_equipment_property.side_effect = (
            lambda tag, prop: {config.TAG_R_COND: -1207.87, config.TAG_Q_REB: 1524.29}[tag])
        no_noise = {k: 1e-12 for k in ("F_feed", "F_top", "F_bottom", "Q_cond", "Q_reb")}
        with patch.object(dwsim_data_generator, "DWSIMInterface", return_value=iface_mock):
            df = dwsim_data_generator.generate_dwsim_data(
                n_points=3, perturbations=[0.0, 250.0, 500.0], sigmas=no_noise)
        self.assertAlmostEqual(df["F_feed_raw"].iloc[2], config.FLOW_FEED_BASE + 500.0, places=3)
        self.assertAlmostEqual(df["Q_cond_raw"].iloc[0], 1207.87, places=3)    # kW, not 1.2
        for call in iface_mock.get_equipment_property.call_args_list:
            self.assertEqual(call.args[1], "Duty")

    def test_perturbation_length_mismatch_raises(self):
        import dwsim_data_generator
        with self.assertRaises(ValueError):
            dwsim_data_generator.generate_dwsim_data(n_points=5, perturbations=[0, 0, 0])

    def test_bio_data_columns(self):
        import config
        import dwsim_data_generator
        iface_mock = _iface_context(MagicMock())
        iface_mock.get_stream_property.return_value = 1.0          # kg/s
        iface_mock.get_bioreactor_results.return_value = {
            "S_gL": 0.09, "P_gL": 44.2, "X_gL": 9.5, "Q_duty_kW": 0.0, "T_out_K": 303.15}
        with patch.object(dwsim_data_generator, "DWSIMInterface", return_value=iface_mock):
            df = dwsim_data_generator.generate_dwsim_bio_data(n_points=4)
        self.assertEqual(len(df), 4)
        for col in ("F_feed_raw", "F_broth_raw", "F_gas_raw", "S_raw", "P_raw",
                    "X_raw", "T_raw", "Q_cool_raw"):
            self.assertIn(col, df.columns)
        # anaerobic DWSIM reports 0 kW -> heat estimated from ethanol (~49 kW here)
        self.assertGreater(df["Q_cool_raw"].mean(), 20.0)
        iface_mock.load_simulation.assert_called_once_with(config.BIO_SIMULATION_FILE)


if __name__ == "__main__":
    unittest.main()