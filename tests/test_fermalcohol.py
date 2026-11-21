"""
Tests unitarios para Utils/models.py -> modelo_fermentacion_odes

Qué se prueba:
  1. calcular_flujo_fermentacion: un valor conocido por cada estrategia
     (Constant, Exponential, Step, Linear), y que fuera de la ventana de
     alimentación el flujo sea siempre 0.
  2. modelo_fermentacion_odes: valores calculados a mano (regresión) para
     el tipo "Fermentation", tanto en lote inicial como en fase alimentada.
  3. Que dV/dt sea siempre exactamente igual al flujo F(t).
  4. Que durante el lote inicial dOdt sea siempre 0 (O2 controlado).
  5. Que cada tipo_mu despache al modelo cinético correcto -- usando en
     cada caso el string exacto que entrega el selectbox real de la UI.

"""

import pytest
 
from Utils.models import calcular_flujo_fermentacion, modelo_fermentacion_odes, INFINITO_PRACTICO
from Utils.kinetics import mu_monod, mu_sigmoidal, mu_completa, mu_fermentacion
 
FLUJO_PARAMS = dict(F_base=0.05, t_alim_inicio=4.0, t_alim_fin=9.0)
 
PARAMS_FERM = dict(
    tipo_mu="Fermentation",
    Ks=1.0, Yxs=0.1, Yps=0.45, Yxo=0.8,
    alpha_lp=4.5, beta_lp=0.4, ms=0.02, mo=0.01, Kd=0.01,
    Kla=100.0, Cs=8.0, Sin=250.0,
    t_batch_inicial_fin=4.0,
    mumax_aerob=0.4, Ks_aerob=0.5, KO_aerob=0.2,
    mumax_anaerob=0.15, Ks_anaerob=1.0, KiS_anaerob=150.0,
    KP_anaerob=80.0, n_p=1.0, KO_inhib_anaerob=0.1,
    estrategia="Constant", F_base=0.05, t_alim_inicio=4.01, t_alim_fin=9.0,
)
 
Y_TEST = [1.2, 20.0, 0.0, 5.0, 0.25]  # [X, S, P, O2, V]
 
 
# calcular_flujo_fermentacion
 
class TestCalcularFlujoFermentacion:
    def test_constante_dentro_de_ventana(self):
        assert calcular_flujo_fermentacion(6, "Constant", **FLUJO_PARAMS) == pytest.approx(0.05)
 
    def test_fuera_de_ventana_es_cero_antes_y_despues(self):
        assert calcular_flujo_fermentacion(1, "Constant", **FLUJO_PARAMS) == 0.0
        assert calcular_flujo_fermentacion(20, "Constant", **FLUJO_PARAMS) == 0.0
 
    def test_exponencial_valor_conocido(self):
        assert calcular_flujo_fermentacion(
            6, "Exponential", **FLUJO_PARAMS, k_exp=0.1
        ) == pytest.approx(0.05 * 2.718281828 ** 0.2, rel=1e-5)
 
    def test_step_antes_y_despues_del_punto_medio(self):
        assert calcular_flujo_fermentacion(5, "Step", **FLUJO_PARAMS) == pytest.approx(0.05)
        assert calcular_flujo_fermentacion(8, "Step", **FLUJO_PARAMS) == pytest.approx(0.10)
 
    def test_lineal_interpola_entre_F_base_y_F_final(self):
        params = dict(FLUJO_PARAMS, F_lineal_fin=0.5)
        assert calcular_flujo_fermentacion(4, "Linear", **params) == pytest.approx(0.05)
        assert calcular_flujo_fermentacion(9, "Linear", **params) == pytest.approx(0.5)
        assert calcular_flujo_fermentacion(6.5, "Linear", **params) == pytest.approx(0.275)
 
    def test_estrategia_desconocida_da_flujo_cero(self):
        assert calcular_flujo_fermentacion(6, "Otra", **FLUJO_PARAMS) == 0.0
 
 
# modelo_fermentacion_odes ("Fermentation")
 
class TestModeloFermentacionOdes:
    def test_valor_conocido_en_fase_alimentada(self):
        dXdt, dSdt, dPdt, dOdt, dVdt = modelo_fermentacion_odes(6, Y_TEST, PARAMS_FERM)
        assert dXdt == pytest.approx(0.201264, rel=1e-5)
        assert dSdt == pytest.approx(40.376693, rel=1e-5)
        assert dPdt == pytest.approx(0.493422, rel=1e-5)
        assert dOdt == pytest.approx(-275.851782, rel=1e-5)
        assert dVdt == pytest.approx(0.05, rel=1e-6)
 
    def test_en_lote_inicial_dOdt_es_siempre_cero(self):
        _, _, _, dOdt, _ = modelo_fermentacion_odes(2, Y_TEST, PARAMS_FERM)
        assert dOdt == 0.0
 
    def test_en_lote_inicial_no_hay_alimentacion_dVdt_es_cero(self):
        _, _, _, _, dVdt = modelo_fermentacion_odes(2, Y_TEST, PARAMS_FERM)
        assert dVdt == 0.0
 
    def test_dVdt_es_siempre_igual_al_flujo(self):
        for t in [0, 2, 4, 6, 9, 15]:
            F_esperado = calcular_flujo_fermentacion(
                t, PARAMS_FERM["estrategia"], PARAMS_FERM["F_base"],
                PARAMS_FERM["t_alim_inicio"], PARAMS_FERM["t_alim_fin"]
            )
            _, _, _, _, dVdt = modelo_fermentacion_odes(t, Y_TEST, PARAMS_FERM)
            assert dVdt == pytest.approx(F_esperado)
 
    def test_volumen_nunca_causa_zerodivisionerror(self):
        try:
            y_v_cero = [1.2, 20.0, 0.0, 5.0, 0.0]
            modelo_fermentacion_odes(6, y_v_cero, PARAMS_FERM)
        except ZeroDivisionError:
            pytest.fail("modelo_fermentacion_odes no debería dividir por cero cuando V=0")
 
 
class TestModeloFermentacionDespachoCorrectoDeCinetica:
    """Verifica que cada tipo_mu use la función de cinética correcta."""
 
    def test_simple_monod_usa_mu_monod(self):
        X, S, P, O2, V = Y_TEST
        params = dict(PARAMS_FERM, tipo_mu="Simple Monod", mumax=0.4)
        dXdt, *_ = modelo_fermentacion_odes(6, Y_TEST, params)
        mu_esperado = mu_monod(S, 0.4, params["Ks"])
        dXdt_esperado = (mu_esperado - params["Kd"]) * X - (0.05 / V) * X
        assert dXdt == pytest.approx(dXdt_esperado, rel=1e-6)
 
    def test_sigmoidal_monod_usa_mu_sigmoidal(self):
        X, S, P, O2, V = Y_TEST
        params = dict(PARAMS_FERM, tipo_mu="Sigmoidal Monod", mumax=0.4, n_sig=3)
        dXdt, *_ = modelo_fermentacion_odes(6, Y_TEST, params)
        mu_esperado = mu_sigmoidal(S, 0.4, params["Ks"], n=3)
        dXdt_esperado = (mu_esperado - params["Kd"]) * X - (0.05 / V) * X
        assert dXdt == pytest.approx(dXdt_esperado, rel=1e-6)
 
    def test_fermentation_usa_suma_de_mu_aerob_y_mu_anaerob(self):
        X, S, P, O2, V = Y_TEST
        dXdt, *_ = modelo_fermentacion_odes(6, Y_TEST, PARAMS_FERM)
        mu_aer_esperado = mu_fermentacion(
            S, P, O2, PARAMS_FERM["mumax_aerob"], PARAMS_FERM["Ks_aerob"], PARAMS_FERM["KO_aerob"],
            0, 1, INFINITO_PRACTICO, INFINITO_PRACTICO, 1, INFINITO_PRACTICO
        )
        mu_anaer_esperado = mu_fermentacion(
            S, P, O2, 0, 1, INFINITO_PRACTICO,
            PARAMS_FERM["mumax_anaerob"], PARAMS_FERM["Ks_anaerob"], PARAMS_FERM["KiS_anaerob"],
            PARAMS_FERM["KP_anaerob"], PARAMS_FERM["n_p"], PARAMS_FERM["KO_inhib_anaerob"]
        )
        mu_esperado = mu_aer_esperado + mu_anaer_esperado
        dXdt_esperado = (mu_esperado - PARAMS_FERM["Kd"]) * X - (0.05 / V) * X
        assert dXdt == pytest.approx(dXdt_esperado, rel=1e-6)
 
    def test_monod_with_restrictions_usa_mu_completa(self):
        X, S, P, O2, V = Y_TEST
        params = dict(
            PARAMS_FERM,
            tipo_mu="Monod with restrictions",
            mumax=0.4, KO=0.1, KP_gen=50.0,
        )
        dXdt, *_ = modelo_fermentacion_odes(6, Y_TEST, params)
        mu_esperado = mu_completa(S, O2, P, 0.4, params["Ks"], KO=0.1, KP=50.0)
        dXdt_esperado = (mu_esperado - params["Kd"]) * X - (0.05 / V) * X
        assert dXdt == pytest.approx(dXdt_esperado, rel=1e-6)