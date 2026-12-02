"""
Digital Twin — Main Router
==========================
Entry point called from main.py. First choose the equipment, then the page:

  Distillation column → DWSIM Simulation · Data Analysis · ML Prediction
  Bioreactor          → DWSIM Simulation · Data Analysis

Both equipments share the same code for signal processing, reconciliation,
plots and KPI cards
"""
import streamlit as st


def digital_twin_page():
    st.sidebar.markdown("---")
    equipment = st.sidebar.radio(
        "Digital Twin — Equipment:",
        ["Distillation Column", "Bioreactor"],
        key="radio_dt_equipment",
    )

    if equipment == "Distillation Column":
        option = st.sidebar.radio(
            "Distillation Column — Options:",
            ["DWSIM Simulation", "Data Analysis", "ML Prediction"],
            key="radio_dt_sub",
        )
        if option == "DWSIM Simulation":
            from Body.digital_twin.simulacion_dwsim import simulacion_dwsim_page
            simulacion_dwsim_page()
        elif option == "Data Analysis":
            from Body.digital_twin.analisis_datos import analisis_datos_page
            analisis_datos_page()
        else:
            from Body.digital_twin.ml_prediction import ml_prediction_page
            ml_prediction_page()
    else:
        option = st.sidebar.radio(
            "Bioreactor — Options:",
            ["DWSIM Simulation", "Data Analysis"],
            key="radio_dt_bio_sub",
        )
        if option == "DWSIM Simulation":
            from Body.digital_twin.bioreactor.simulacion_bioreactor import simulacion_bioreactor_page
            simulacion_bioreactor_page()
        else:
            from Body.digital_twin.bioreactor.analisis_datos_bioreactor import analisis_datos_bioreactor_page
            analisis_datos_bioreactor_page()
