"""
Tests unitarios para Utils/ajuste_parametros.py

Qué se prueba:
  1. calculate_feed_rate: un valor conocido por cada estrategia (Constant,
     Linear, Exponential (Simple), Exponential (constant mu), Step), y que
     fuera de la ventana de alimentación el flujo sea siempre 0.
  2. modelo_ode_batch_ajuste: un valor calculado a mano (regresión), y que
     dO2dt sea siempre 0 (simplificación del modelo original).
  3. modelo_ode_fedbatch_ajuste: un valor calculado a mano (regresión), que
     lance ValueError si no se le dan exactamente 6 parámetros, y que dVdt
     sea siempre igual al flujo calculado por calculate_feed_rate.
  4. modelo_fermentacion_ajuste: un valor calculado a mano para "Simple
     Monod", y que cada tipo_mu despache al modelo cinético correcto --
     usando en cada caso el string EXACTO que entrega el selectbox real.

No se vuelve a probar la fórmula interna de mu_monod/mu_sigmoidal/
mu_completa/mu_fermentacion, eso ya está cubierto en test_kinetics.py.
"""

import pytest

from Utils.ajuste_params import (
    calculate_feed_rate,
    modelo_ode_batch_ajuste,
    modelo_ode_fedbatch_ajuste,
    modelo_fermentacion_ajuste,
)
from Utils.kinetics import mu_monod, mu_sigmoidal, mu_completa, mu_fermentacion


# calculate_feed_rate

class TestCalculateFeedRate:
    def test_constante(self):
        assert calculate_feed_rate(5, "Constant", 0, 10, 0.1, 0.5) == pytest.approx(0.5)

    def test_fuera_de_ventana_antes_y_despues(self):
        assert calculate_feed_rate(-1, "Constant", 0, 10, 0.1, 0.5) == 0.0
        assert calculate_feed_rate(15, "Constant", 0, 10, 0.1, 0.5) == 0.0

    def test_linear_en_el_punto_medio(self):
        # F_min=0.1, F_max=0.5, en t=5 de una ventana [0,10] -> punto medio
        assert calculate_feed_rate(5, "Linear", 0, 10, 0.1, 0.5) == pytest.approx(0.3)

    def test_linear_en_los_extremos(self):
        assert calculate_feed_rate(0, "Linear", 0, 10, 0.1, 0.5) == pytest.approx(0.1)
        assert calculate_feed_rate(10, "Linear", 0, 10, 0.1, 0.5) == pytest.approx(0.5)

    def test_exponential_simple_valor_conocido(self):
        # k = ln(F_max/F_min)/(t_end-t_start) = ln(5)/10 ; F = F_min*exp(k*(t-t_start))
        import numpy as np
        k = np.log(0.5 / 0.1) / 10
        esperado = 0.1 * np.exp(k * 5)
        assert calculate_feed_rate(5, "Exponential (Simple)", 0, 10, 0.1, 0.5) == pytest.approx(esperado, rel=1e-6)

    def test_exponential_mu_constante_valor_conocido(self):
        # F = (mu_set/Yxs) * X * V / Sf = (0.2/0.5)*2.0*1.0/100
        # F_min=0.0 para que el resultado no se recorte por el límite inferior
        esperado = (0.2 / 0.5) * 2.0 * 1.0 / 100
        F = calculate_feed_rate(5, "Exponential (constant mu)", 0, 10, 0.0, 5.0,
                                 mu_set=0.2, Xs_f_ratio=0.5, Sf=100, X_current=2.0, V_current=1.0)
        assert F == pytest.approx(esperado, rel=1e-6)

    def test_exponential_mu_constante_sin_datos_da_cero(self):
        # Si faltan X_current/V_current/mu_set, debe devolver 0 en vez de fallar
        assert calculate_feed_rate(5, "Exponential (constant mu)", 0, 10, 0.1, 5.0) == 0.0

    def test_step_usa_el_valor_del_escalon_vigente(self):
        steps = [(2, 0.1), (5, 0.3), (8, 0.2)]
        # Antes del escalón en t=5, debe seguir en el valor del escalón anterior (0.1)
        assert calculate_feed_rate(3, "Step", 0, 10, 0.0, 1.0, step_data=steps) == pytest.approx(0.1)
        # Después de t=5, debe pasar al valor de ese escalón (0.3)
        assert calculate_feed_rate(6, "Step", 0, 10, 0.0, 1.0, step_data=steps) == pytest.approx(0.3)

    def test_estrategia_desconocida_da_flujo_cero(self):
        assert calculate_feed_rate(5, "Rara", 0, 10, 0.1, 0.5) == 0.0

    def test_linear_con_ventana_degenerada_en_t_igual_t_start(self):
        # t_start == t_end: caso límite, debe devolver F_max justo en ese instante
        assert calculate_feed_rate(5, "Linear", 5, 5, 0.1, 0.5) == pytest.approx(0.5)

    def test_exponential_simple_con_ventana_degenerada(self):
        assert calculate_feed_rate(5, "Exponential (Simple)", 5, 5, 0.1, 0.5) == pytest.approx(0.5)

    def test_exponential_simple_con_F_min_practicamente_cero(self):
        # F_min <= 1e-9 activa la rama de "else" (F_min if F_min>1e-9 else 0.0)
        assert calculate_feed_rate(5, "Exponential (Simple)", 0, 10, 0.0, 0.5) == 0.0

    def test_exponential_mu_constante_con_X_current_negativo(self):
        # Dispara la protección interna (línea 53 original): X_current < 0
        F = calculate_feed_rate(5, "Exponential (constant mu)", 0, 10, 0.0, 5.0,
                                 mu_set=0.2, Xs_f_ratio=0.5, Sf=100, X_current=-1.0, V_current=1.0)
        assert F == 0.0

    def test_step_con_step_data_vacio_da_flujo_cero(self):
        assert calculate_feed_rate(5, "Step", 0, 10, 0.0, 1.0, step_data=[]) == 0.0
        assert calculate_feed_rate(5, "Step", 0, 10, 0.0, 1.0, step_data=None) == 0.0

    def test_step_despues_del_ultimo_escalon_mantiene_su_valor(self):
        # t=9 está después del último escalón definido (en t=8), dentro de
        # la ventana [0,10] -> debe mantener el valor del último escalón
        steps = [(2, 0.1), (5, 0.3), (8, 0.2)]
        assert calculate_feed_rate(9, "Step", 0, 10, 0.0, 1.0, step_data=steps) == pytest.approx(0.2)


# modelo_ode_batch_ajuste

class TestModeloOdeBatchAjuste:
    def test_valor_conocido(self):
        y = [1.0, 20.0, 0.0, 5.0]
        params = [0.5, 0.2, 0.5, 0.01, 0.3]
        dXdt, dSdt, dPdt, dO2dt = modelo_ode_batch_ajuste(0, y, params)
        assert dXdt == pytest.approx(0.485050, rel=1e-5)
        assert dSdt == pytest.approx(-0.990099, rel=1e-5)
        assert dPdt == pytest.approx(0.148515, rel=1e-5)

    def test_dO2dt_siempre_es_cero(self):
        # Simplificación explícita del modelo original: O2 no se simula aquí
        y = [1.0, 20.0, 0.0, 5.0]
        params = [0.5, 0.2, 0.5, 0.01, 0.3]
        _, _, _, dO2dt = modelo_ode_batch_ajuste(0, y, params)
        assert dO2dt == 0


# modelo_ode_fedbatch_ajuste

class TestModeloOdeFedbatchAjuste:
    FEED_PARAMS = dict(strategy="Constant", t_start=0, t_end=20, F_min=0.0, F_max=0.1,
                        Sf=100.0, Xf=0.0, Pf=0.0)

    def test_valor_conocido(self):
        y = [1.0, 20.0, 0.0, 5.0, 2.0]
        params = [0.5, 0.2, 0.5, 0.01, 0.3, 100.0]
        dXdt, dSdt, dPdt, dO2dt, dVdt = modelo_ode_fedbatch_ajuste(5, y, params, self.FEED_PARAMS)
        assert dXdt == pytest.approx(0.353223, rel=1e-5)
        assert dSdt == pytest.approx(3.173554, rel=1e-5)
        assert dPdt == pytest.approx(0.123967, rel=1e-5)
        assert dVdt == pytest.approx(0.1, rel=1e-6)

    def test_lanza_valueerror_si_no_son_6_parametros(self):
        y = [1.0, 20.0, 0.0, 5.0, 2.0]
        with pytest.raises(ValueError):
            modelo_ode_fedbatch_ajuste(5, y, [0.5, 0.2, 0.5], self.FEED_PARAMS)

    def test_dVdt_siempre_igual_al_flujo(self):
        y = [1.0, 20.0, 0.0, 5.0, 2.0]
        params = [0.5, 0.2, 0.5, 0.01, 0.3, 100.0]
        for t in [0, 5, 10, 20, 25]:
            F_esperado = calculate_feed_rate(
                t, self.FEED_PARAMS["strategy"], self.FEED_PARAMS["t_start"], self.FEED_PARAMS["t_end"],
                self.FEED_PARAMS["F_min"], self.FEED_PARAMS["F_max"]
            )
            _, _, _, _, dVdt = modelo_ode_fedbatch_ajuste(t, y, params, self.FEED_PARAMS)
            assert dVdt == pytest.approx(F_esperado)

    def test_inhibicion_por_sustrato_reduce_mu_a_concentraciones_altas(self):
        # Efecto Haldane: con Ksi finito, mu debe bajar cuando S es muy alto,
        # comparado con un Ksi enorme (equivalente a "sin inhibición")
        y_S_alto = [1.0, 300.0, 0.0, 5.0, 2.0]
        params_con_inhib = [0.5, 0.2, 0.5, 0.01, 0.3, 50.0]
        params_sin_inhib = [0.5, 0.2, 0.5, 0.01, 0.3, 1e9]
        dXdt_con_inhib, *_ = modelo_ode_fedbatch_ajuste(5, y_S_alto, params_con_inhib, self.FEED_PARAMS)
        dXdt_sin_inhib, *_ = modelo_ode_fedbatch_ajuste(5, y_S_alto, params_sin_inhib, self.FEED_PARAMS)
        assert dXdt_con_inhib < dXdt_sin_inhib


# modelo_fermentacion_ajuste

class TestModeloFermentacionAjuste:
    PARAMS_BASE = dict(
        Ks=1.0, Yxs=0.1, Yps=0.45, Yxo=0.8,
        alpha_lp=2.2, beta_lp=0.05, ms=0.02, mo=0.01, Kd=0.01,
        Kla=100.0, Cs=7.5, Sin=250.0,
        t_batch_inicial_fin=4.0, t_alim_inicio=4.01, t_alim_fin=9.0,
        estrategia="Constant", F_base=0.05,
    )
    Y_TEST = [1.2, 20.0, 0.0, 5.0, 0.25]

    def test_valor_conocido_simple_monod(self):
        params = dict(self.PARAMS_BASE, tipo_mu="Simple Monod", mumax=0.4)
        dXdt, dSdt, dPdt, dOdt, dVdt = modelo_fermentacion_ajuste(6, self.Y_TEST, params)
        assert dXdt == pytest.approx(0.205143, rel=1e-5)
        assert dSdt == pytest.approx(39.036317, rel=1e-5)
        assert dPdt == pytest.approx(1.065714, rel=1e-5)
        assert dOdt == pytest.approx(-334.428571, rel=1e-5)

    def test_simple_monod_usa_mu_monod(self):
        X, S, P, O2, V = self.Y_TEST
        params = dict(self.PARAMS_BASE, tipo_mu="Simple Monod", mumax=0.4)
        dXdt, *_ = modelo_fermentacion_ajuste(6, self.Y_TEST, params)
        mu_esperado = mu_monod(S, 0.4, params["Ks"])
        dXdt_esperado = (mu_esperado - params["Kd"]) * X - (0.05 / V) * X
        assert dXdt == pytest.approx(dXdt_esperado, rel=1e-6)

    def test_sigmoidal_monod_usa_mu_sigmoidal(self):
        X, S, P, O2, V = self.Y_TEST
        params = dict(self.PARAMS_BASE, tipo_mu="Sigmoidal Monod", mumax=0.4, n_sig=2)
        dXdt, *_ = modelo_fermentacion_ajuste(6, self.Y_TEST, params)
        mu_esperado = mu_sigmoidal(S, 0.4, params["Ks"], 2)
        dXdt_esperado = (mu_esperado - params["Kd"]) * X - (0.05 / V) * X
        assert dXdt == pytest.approx(dXdt_esperado, rel=1e-6)

    def test_monod_with_restrictions_usa_mu_completa(self):
        X, S, P, O2, V = self.Y_TEST
        params = dict(self.PARAMS_BASE, tipo_mu="Monod with restrictions", mumax=0.4, KO=0.1, KP_gen=50.0)
        dXdt, *_ = modelo_fermentacion_ajuste(6, self.Y_TEST, params)
        mu_esperado = mu_completa(S, O2, P, 0.4, params["Ks"], params["KO"], params["KP_gen"])
        dXdt_esperado = (mu_esperado - params["Kd"]) * X - (0.05 / V) * X
        assert dXdt == pytest.approx(dXdt_esperado, rel=1e-6)

    def test_fermentation_usa_mu_fermentacion_mixta(self):
        X, S, P, O2, V = self.Y_TEST
        params = dict(
            self.PARAMS_BASE, tipo_mu="Fermentation",  # string real que entrega el selectbox
            mumax_aerob=0.4, Ks_aerob=0.5, KO_aerob=0.2,
            mumax_anaerob=0.15, Ks_anaerob=1.0, KiS_anaerob=150.0,
            KP_anaerob=80.0, n_p=1.0, KO_inhib_anaerob=0.1,
        )
        dXdt, *_ = modelo_fermentacion_ajuste(6, self.Y_TEST, params)
        mu_esperado = mu_fermentacion(
            S, P, O2, params["mumax_aerob"], params["Ks_aerob"], params["KO_aerob"],
            params["mumax_anaerob"], params["Ks_anaerob"], params["KiS_anaerob"],
            params["KP_anaerob"], params["n_p"], params["KO_inhib_anaerob"]
        )
        dXdt_esperado = (mu_esperado - params["Kd"]) * X - (0.05 / V) * X
        assert dXdt == pytest.approx(dXdt_esperado, rel=1e-6)

    def test_tipo_mu_fermentaction_literal_tambien_usa_mu_fermentacion(self):
        # Cubre la rama tal cual está escrita en el código (con el typo
        # "Fermentaction"). En la UI real esta rama es inalcanzable porque
        # el selectbox nunca produce ese string exacto -- pero la rama
        # existe en el código y aquí se verifica que, si alguna vez SÍ se
        # le pasa ese valor literal, hace lo que promete (usar mu_fermentacion).
        X, S, P, O2, V = self.Y_TEST
        params = dict(
            self.PARAMS_BASE, tipo_mu="Fermentaction",
            mumax_aerob=0.4, Ks_aerob=0.5, KO_aerob=0.2,
            mumax_anaerob=0.15, Ks_anaerob=1.0, KiS_anaerob=150.0,
            KP_anaerob=80.0, n_p=1.0, KO_inhib_anaerob=0.1,
        )
        dXdt, *_ = modelo_fermentacion_ajuste(6, self.Y_TEST, params)
        mu_esperado = mu_fermentacion(
            S, P, O2, params["mumax_aerob"], params["Ks_aerob"], params["KO_aerob"],
            params["mumax_anaerob"], params["Ks_anaerob"], params["KiS_anaerob"],
            params["KP_anaerob"], params["n_p"], params["KO_inhib_anaerob"]
        )
        dXdt_esperado = (mu_esperado - params["Kd"]) * X - (0.05 / V) * X
        assert dXdt == pytest.approx(dXdt_esperado, rel=1e-6)

    def test_estrategia_exponential_calcula_flujo_creciente(self):
        params = dict(self.PARAMS_BASE, tipo_mu="Simple Monod", mumax=0.4,
                       estrategia="Exponential", k_exp=0.1)
        _, _, _, _, dVdt_temprano = modelo_fermentacion_ajuste(4.5, self.Y_TEST, params)
        _, _, _, _, dVdt_tarde = modelo_fermentacion_ajuste(8.0, self.Y_TEST, params)
        # El flujo exponencial crece con el tiempo dentro de la ventana
        assert dVdt_tarde > dVdt_temprano

    def test_estrategia_step_cambia_de_valor_en_el_punto_medio(self):
        params = dict(self.PARAMS_BASE, tipo_mu="Simple Monod", mumax=0.4, estrategia="Step")
        # t_medio = 4.01 + (9-4.01)/2 = 6.505
        _, _, _, _, dVdt_antes = modelo_fermentacion_ajuste(5.0, self.Y_TEST, params)
        _, _, _, _, dVdt_despues = modelo_fermentacion_ajuste(8.0, self.Y_TEST, params)
        assert dVdt_antes == pytest.approx(0.05)
        assert dVdt_despues == pytest.approx(0.10)

    def test_estrategia_linear_interpola_entre_F_base_y_F_lineal_fin(self):
        params = dict(self.PARAMS_BASE, tipo_mu="Simple Monod", mumax=0.4,
                       estrategia="Linear", F_lineal_fin=0.5)
        _, _, _, _, dVdt_inicio = modelo_fermentacion_ajuste(4.01, self.Y_TEST, params)
        _, _, _, _, dVdt_fin = modelo_fermentacion_ajuste(9.0, self.Y_TEST, params)
        assert dVdt_inicio == pytest.approx(0.05, rel=1e-3)
        assert dVdt_fin == pytest.approx(0.5, rel=1e-3)

    def test_en_lote_inicial_dOdt_es_cero(self):
        # t=2 está antes de t_batch_inicial_fin=4.0 -> lote inicial
        params = dict(self.PARAMS_BASE, tipo_mu="Simple Monod", mumax=0.4)
        _, _, _, dOdt, _ = modelo_fermentacion_ajuste(2, self.Y_TEST, params)
        assert dOdt == 0.0

    def test_estrategia_linear_con_ventana_degenerada_usa_F_base(self):
        # t_alim_inicio == t_alim_fin (ventana de ancho cero) -> delta_t<=1e-6,
        # cae al "else: F = F_base" en vez de calcular una pendiente
        params = dict(self.PARAMS_BASE, tipo_mu="Simple Monod", mumax=0.4,
                       estrategia="Linear", t_alim_inicio=6.0, t_alim_fin=6.0,
                       F_lineal_fin=99.0)
        _, _, _, _, dVdt = modelo_fermentacion_ajuste(6.0, self.Y_TEST, params)
        assert dVdt == pytest.approx(params["F_base"])