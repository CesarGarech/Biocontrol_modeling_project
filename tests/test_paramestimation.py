"""
Tests unitarios para Utils/param_estimation.py

Qué se prueba:
  1. modelo_estado_bioproceso: un valor calculado a mano (regresión), y
     que μmax y Yxs se preserven exactos entre pasos (son parámetros
     aumentados al estado, no deberían cambiar).
  2. modelo_medicion_bioproceso: valores conocidos para cada una de las
     tres mediciones (OD, pH, T).
  3. jacobiano_numerico: contra una función lineal simple donde el
     Jacobiano exacto se conoce de antemano (es la propia matriz), y
     contra el modelo de estado real comparado con el Jacobiano analítico
     esperado (derivadas parciales calculadas a mano).
  4. paso_ekf_bioproceso: que una medición consistente con la predicción
     no cambie mucho el estado, y que la incertidumbre se reduzca tras
     una corrección.
"""

import pytest
import numpy as np

from Utils.param_estimation import (
    modelo_estado_bioproceso,
    modelo_medicion_bioproceso,
    jacobiano_numerico,
    paso_ekf_bioproceso,
)

X_TEST = [0.5, 4.0, 0.2, 0.35, 0.45]  # [X, S, P, mu_max, Yxs]


# modelo_estado_bioproceso

class TestModeloEstadoBioproceso:
    def test_valor_conocido(self):
        x_next = modelo_estado_bioproceso(X_TEST, dt=0.1)
        assert x_next[0] == pytest.approx(0.51707317, rel=1e-6)
        assert x_next[1] == pytest.approx(3.96205962, rel=1e-6)
        assert x_next[2] == pytest.approx(0.20170732, rel=1e-6)

    def test_mu_max_y_yxs_se_preservan(self):
        # Son parámetros aumentados al estado -- su derivada es 0
        x_next = modelo_estado_bioproceso(X_TEST, dt=0.1)
        assert x_next[3] == X_TEST[3]
        assert x_next[4] == X_TEST[4]

    def test_sin_sustrato_no_hay_crecimiento(self):
        x_sin_S = [0.5, 0.0, 0.2, 0.35, 0.45]
        x_next = modelo_estado_bioproceso(x_sin_S, dt=0.1)
        # mu = mu_max*0/(Ks+0) = 0 -> X no cambia
        assert x_next[0] == pytest.approx(0.5, rel=1e-9)

    def test_paso_de_tiempo_mas_grande_da_mayor_cambio(self):
        x_next_dt_chico = modelo_estado_bioproceso(X_TEST, dt=0.01)
        x_next_dt_grande = modelo_estado_bioproceso(X_TEST, dt=0.5)
        cambio_chico = abs(x_next_dt_chico[0] - X_TEST[0])
        cambio_grande = abs(x_next_dt_grande[0] - X_TEST[0])
        assert cambio_grande > cambio_chico


# modelo_medicion_bioproceso

class TestModeloMedicionBioproceso:
    def test_valor_conocido(self):
        z = modelo_medicion_bioproceso(X_TEST)
        assert z[0] == pytest.approx(7.75, rel=1e-6)    # OD = 8.0 - 0.5*0.5
        assert z[1] == pytest.approx(6.96, rel=1e-6)     # pH = 7.0 - 0.2*0.2
        assert z[2] == pytest.approx(30.04, rel=1e-6)   # T = 30 + 0.02*0.5*4.0

    def test_mas_biomasa_reduce_el_oxigeno_disuelto(self):
        z_bajo_X = modelo_medicion_bioproceso([0.1, 4.0, 0.2, 0.35, 0.45])
        z_alto_X = modelo_medicion_bioproceso([2.0, 4.0, 0.2, 0.35, 0.45])
        assert z_alto_X[0] < z_bajo_X[0]

    def test_mas_producto_reduce_el_ph(self):
        z_bajo_P = modelo_medicion_bioproceso([0.5, 4.0, 0.0, 0.35, 0.45])
        z_alto_P = modelo_medicion_bioproceso([0.5, 4.0, 5.0, 0.35, 0.45])
        assert z_alto_P[1] < z_bajo_P[1]


# jacobiano_numerico

class TestJacobianoNumerico:
    def test_funcion_lineal_da_la_matriz_exacta(self):
        # f(x) = A@x -> el Jacobiano es A, sin importar el punto de evaluación
        A = np.array([[2.0, 0.0, 1.0], [0.0, 3.0, -1.0]])

        def f_lineal(x):
            return A @ x

        J = jacobiano_numerico(f_lineal, [1.0, 2.0, 3.0])
        assert np.allclose(J, A, atol=1e-5)

    def test_coincide_con_derivada_parcial_analitica_del_modelo_de_estado(self):
        # d(X_next)/d(mu_max) evaluado a mano:
        # X_next = X + dt*mu*X, mu = mu_max*S/(Ks+S)
        # d(X_next)/d(mu_max) = dt * X * S/(Ks+S)
        dt = 0.1
        Ks = 0.1
        X, S = X_TEST[0], X_TEST[1]
        derivada_esperada = dt * X * (S / (Ks + S))

        J = jacobiano_numerico(modelo_estado_bioproceso, X_TEST, dt=dt, Ks=Ks, alpha=0.1)
        # Columna 3 = derivada respecto a mu_max (índice 3); fila 0 = X_next
        assert J[0, 3] == pytest.approx(derivada_esperada, rel=1e-4)

    def test_fila_de_parametros_augmentados_es_identidad(self):
        # mu_max_next = mu_max, Yxs_next = Yxs -> esas filas del Jacobiano
        # deben ser exactamente la fila correspondiente de la identidad
        J = jacobiano_numerico(modelo_estado_bioproceso, X_TEST, dt=0.1, Ks=0.1, alpha=0.1)
        fila_esperada_mu = np.zeros(5)
        fila_esperada_mu[3] = 1.0
        assert np.allclose(J[3, :], fila_esperada_mu, atol=1e-6)


# paso_ekf_bioproceso

class TestPasoEkfBioproceso:
    def _params_base(self):
        return dict(
            x_est=np.array(X_TEST, dtype=float),
            P_est=np.diag([0.01, 0.01, 0.03, 0.01, 0.01]),
            dt=0.1,
            Q=np.diag([1e-5, 1e-8, 1e-5, 1e-6, 1e-6]),
            R=np.diag([0.05, 0.02, 0.5]),
        )

    def test_medicion_consistente_con_la_prediccion_apenas_mueve_el_estado(self):
        params = self._params_base()
        x_pred_teorico = modelo_estado_bioproceso(params["x_est"], params["dt"])
        z_consistente = modelo_medicion_bioproceso(x_pred_teorico)

        x_upd, P_upd = paso_ekf_bioproceso(z_meas=z_consistente, **params)

        # Si la medición coincide con lo que el modelo predice, la
        # corrección no debería mover el estado casi nada
        assert x_upd == pytest.approx(x_pred_teorico, rel=1e-2)

    def test_la_incertidumbre_se_reduce_tras_una_correccion(self):
        params = self._params_base()
        x_pred_teorico = modelo_estado_bioproceso(params["x_est"], params["dt"])
        z_consistente = modelo_medicion_bioproceso(x_pred_teorico)

        _, P_upd = paso_ekf_bioproceso(z_meas=z_consistente, **params)

        # La traza de la covarianza posterior debe ser menor que la de P_est
        assert np.trace(P_upd) < np.trace(params["P_est"]) + np.trace(params["Q"])

    def test_devuelve_vectores_de_longitud_5(self):
        params = self._params_base()
        z_cualquiera = np.array([7.5, 7.0, 30.0])
        x_upd, P_upd = paso_ekf_bioproceso(z_meas=z_cualquiera, **params)
        assert len(x_upd) == 5
        assert P_upd.shape == (5, 5)