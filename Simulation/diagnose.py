"""
DWSIM 10 connection diagnostic
TEMPORAL
"""
import os
import sys
import traceback

import config as cfg
from dwsim_interface import DWSIMInterface, detect_runtime


def step(title):
    print(f"\n=== {title} ===")


def main():
    sim = sys.argv[1] if len(sys.argv) > 1 else cfg.SIMULATION_FILE
    if not os.path.isabs(sim):
        sim = os.path.join(cfg.CURRENT_DIR, sim)

    step("1. Paths")
    print("Python          :", sys.version.split()[0], sys.executable)
    print("DWSIM folder    :", cfg.DWSIM_INSTALL_PATH)
    print("Automation.dll  :", os.path.isfile(os.path.join(cfg.DWSIM_INSTALL_PATH, "DWSIM.Automation.dll")))
    print("Runtime (config):", cfg.DWSIM_DOTNET_RUNTIME, "-> detected:", detect_runtime(cfg.DWSIM_INSTALL_PATH))
    print("Flowsheet       :", sim, os.path.isfile(sim))
    try:
        names = os.listdir(cfg.DWSIM_INSTALL_PATH)
        print("coreclr.dll / runtimeconfig present:",
              [n for n in names if n in ("coreclr.dll", "hostfxr.dll") or n.endswith(".runtimeconfig.json")])
    except OSError as e:
        print("Cannot list DWSIM folder:", e)

    step("2. Start .NET + DWSIM Automation")
    dw = DWSIMInterface(cfg.DWSIM_INSTALL_PATH)
    import pythonnet
    print("pythonnet runtime:", pythonnet.get_runtime_info())
    print("Automation type  :", type(dw._automation).__name__)

    step("3. Load flowsheet")
    dw.load_simulation(sim)
    print("Compounds:", dw.get_available_compounds())
    for tag, tname in dw.list_objects():
        print(f"  {tag:<20} {tname}")

    step("4. Solve as-is")
    dw.run_simulation()
    print("OK")

    is_bio = any(t == cfg.BIO_TAG_REACTOR for t, _ in dw.list_objects())
    if is_bio:
        step("5. Bioreactor results")
        print(dw.get_bioreactor_results(cfg.BIO_TAG_REACTOR))
        try:
            print("Property IDs:", dw.list_properties(cfg.BIO_TAG_REACTOR))
        except Exception as e:
            print("list_properties:", e)
        step("6. Round trip: feed +10 %")
        f = dw.get_stream_property(cfg.BIO_TAG_FEED, "MassFlow") * 3600
        dw.set_stream_mass_flow(cfg.BIO_TAG_FEED, f * 1.1)
        dw.run_simulation()
        print("feed kg/h", f, "->", dw.get_stream_property(cfg.BIO_TAG_FEED, "MassFlow") * 3600)
        print(dw.get_bioreactor_results(cfg.BIO_TAG_REACTOR))
    else:
        step("5. Shortcut column results")
        print(dw.get_column_results(cfg.TAG_COLUMN))
        try:
            print("Property IDs:", dw.list_properties(cfg.TAG_COLUMN))
        except Exception as e:
            print("list_properties:", e)
        print("Condenser duty (energy stream, kW):", dw.get_equipment_property(cfg.TAG_R_COND, "Duty"))
        step("6. Round trip: reflux ratio x1.2")
        r = dw.get_equipment_property(cfg.TAG_COLUMN, "RefluxRatio")
        dw.set_column_parameters(cfg.TAG_COLUMN, reflux_ratio=r * 1.2)
        dw.run_simulation()
        print("R", r, "->", dw.get_equipment_property(cfg.TAG_COLUMN, "RefluxRatio"))
        print(dw.get_column_results(cfg.TAG_COLUMN))
    dw.close_simulation()
    print("\nAll steps passed.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)