"""
Tests unitarios para Utils/models.py -> análisis de sensibilidad

Qué se prueba:
  1. modelo_lote_sensibilidad: un valor calculado a mano (regresión), y
     que la ausencia de término de mantenimiento en dSdt se preserva tal
     cual está en el código original.
  2. calcular_factores_variacion: que los extremos coincidan con el rango
     dado en porcentaje, y que el número de puntos sea el pedido.
  3. construir_parametros_sensibilidad: que cada opción del selectbox
     "Key parameter" multiplique EXACTAMENTE el parámetro correspondiente
     por el factor, dejando los demás en su valor base.
  4. coeficiente_variacion: que reproduzca exactamente lo que hace pandas
     con .std()/.mean() (ddof=1, no ddof=0), verificado contra pandas
     directamente.
"""

import pytest
import numpy as np

from Utils.models import (
    modelo_lote_sensibilidad,
    calcular_factores_variacion,
    construir_parametros_sensibilidad,
    coeficiente_variacion,
)

PARAMS_BASE = dict(mumax=0.5, Ks=0.2, Yxs=0.5, Kd=0.01, Ypx=0.3, Kla=20.0, Cs=8.0, mo=0.05)
Y_TEST = [1.0, 20.0, 0.0, 5.0]  # [X, S, P, O2]


# modelo_lote_sensibilidad

class TestModeloLoteSensibilidad:
    def test_valor_conocido(self):
        dXdt, dSdt, dPdt, dOdt = modelo_lote_sensibilidad(0, Y_TEST, **PARAMS_BASE)
        assert dXdt == pytest.approx(0.485050, rel=1e-5)
        assert dSdt == pytest.approx(-0.990099, rel=1e-5)
        assert dPdt == pytest.approx(0.148515, rel=1e-5)
        assert dOdt == pytest.approx(58.959901, rel=1e-5)

    def test_no_tiene_termino_de_mantenimiento_en_sustrato(self):
        # Este modelo simplificado NO tiene término de mantenimiento 
        X, S, P, O2 = Y_TEST
        mu = PARAMS_BASE["mumax"] * S / (PARAMS_BASE["Ks"] + S)
        dSdt_esperado = (-mu / PARAMS_BASE["Yxs"]) * X
        _, dSdt, _, _ = modelo_lote_sensibilidad(0, Y_TEST, **PARAMS_BASE)
        assert dSdt == pytest.approx(dSdt_esperado, rel=1e-9)

    def test_siempre_usa_monod_simple_sin_despachar_tipo_mu(self):
        from Utils.kinetics import mu_monod
        X, S, P, O2 = Y_TEST
        mu_esperado = mu_monod(S, PARAMS_BASE["mumax"], PARAMS_BASE["Ks"])
        dXdt_esperado = mu_esperado * X - PARAMS_BASE["Kd"] * X
        dXdt, _, _, _ = modelo_lote_sensibilidad(0, Y_TEST, **PARAMS_BASE)
        assert dXdt == pytest.approx(dXdt_esperado, rel=1e-6)

    def test_mayor_kd_reduce_el_crecimiento_neto(self):
        params_kd_bajo = dict(PARAMS_BASE, Kd=0.01)
        params_kd_alto = dict(PARAMS_BASE, Kd=0.3)
        dXdt_bajo, *_ = modelo_lote_sensibilidad(0, Y_TEST, **params_kd_bajo)
        dXdt_alto, *_ = modelo_lote_sensibilidad(0, Y_TEST, **params_kd_alto)
        assert dXdt_alto < dXdt_bajo


# calcular_factores_variacion

class TestCalcularFactoresVariacion:
    def test_extremos_coinciden_con_el_rango_en_porcentaje(self):
        # rango de -50% a +100% -> factores de 0.5 a 2.0
        factores = calcular_factores_variacion(-50, 100, 5)
        assert factores[0] == pytest.approx(0.5)
        assert factores[-1] == pytest.approx(2.0)

    def test_numero_de_puntos_es_el_pedido(self):
        factores = calcular_factores_variacion(0, 100, 7)
        assert len(factores) == 7

    def test_rango_cero_a_cero_da_todos_los_factores_en_uno(self):
        factores = calcular_factores_variacion(0, 0, 4)
        assert np.allclose(factores, 1.0)

    def test_punto_medio_de_rango_simetrico(self):
        # rango de 0% a 100%, 3 puntos -> 1.0, 1.5, 2.0
        factores = calcular_factores_variacion(0, 100, 3)
        assert factores[1] == pytest.approx(1.5)


# construir_parametros_sensibilidad

class TestConstruirParametrosSensibilidad:
    BASE = dict(mumax_base=0.5, Ks_base=0.2, Yxs_base=0.5, Kd_base=0.01)

    def test_mu_max_se_multiplica_por_el_factor(self):
        params = construir_parametros_sensibilidad("μ_max", 1.5, **self.BASE)
        assert params == [0.75, 0.2, 0.5, 0.01]

    def test_ks_se_multiplica_por_el_factor(self):
        params = construir_parametros_sensibilidad("K_s", 2.0, **self.BASE)
        assert params == [0.5, 0.4, 0.5, 0.01]

    def test_yxs_se_multiplica_por_el_factor(self):
        params = construir_parametros_sensibilidad("Yxs", 0.5, **self.BASE)
        assert params == [0.5, 0.2, 0.25, 0.01]

    def test_kd_se_multiplica_por_el_factor_cuando_no_es_ninguno_de_los_otros(self):
        # El código original usa un "else" final para Kd (cualquier string
        # que no sea "μ_max", "K_s" o "Yxs" cae aquí, incluyendo "Kd")
        params = construir_parametros_sensibilidad("Kd", 3.0, **self.BASE)
        assert params == [0.5, 0.2, 0.5, 0.03]

    def test_factor_1_no_cambia_ningun_parametro(self):
        params = construir_parametros_sensibilidad("μ_max", 1.0, **self.BASE)
        assert params == [0.5, 0.2, 0.5, 0.01]


# coeficiente_variacion

class TestCoeficienteVariacion:
    def test_coincide_exactamente_con_pandas_std_sobre_mean(self):
        import pandas as pd
        valores = [10.0, 12.0, 11.0, 9.5, 13.2]
        df = pd.DataFrame({"x": valores})
        esperado_pandas = float(df["x"].std() / df["x"].mean())
        assert coeficiente_variacion(valores) == pytest.approx(esperado_pandas, rel=1e-9)

    def test_valores_identicos_dan_coeficiente_cero(self):
        # Sin variación entre simulaciones, el coeficiente de variación es 0
        assert coeficiente_variacion([5.0, 5.0, 5.0, 5.0]) == pytest.approx(0.0, abs=1e-9)

    def test_mayor_dispersion_da_mayor_coeficiente(self):
        valores_poco_dispersos = [10.0, 10.1, 9.9, 10.0]
        valores_muy_dispersos = [10.0, 15.0, 5.0, 12.0]
        cv_bajo = coeficiente_variacion(valores_poco_dispersos)
        cv_alto = coeficiente_variacion(valores_muy_dispersos)
        assert cv_alto > cv_bajo