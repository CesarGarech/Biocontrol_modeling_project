"""
Tests unitarios para models.py -> modelo_fedbatch

Qué se prueba:
  1. calcular_flujo: un valor conocido por cada estrategia (Constant,
     Exponential, Step, Linear), y que fuera de la ventana de alimentación
     el flujo sea siempre 0.
  2. modelo_fedbatch: un valor calculado a mano (regresión).
  3. Que dV/dt sea siempre exactamente igual al flujo F(t).
  4. Que cada type_mu despache al modelo cinético correcto, igual que en
     el modelo batch.

"""

import pytest

from Utils.models import calcular_flujo, modelo_fedbatch
from Utils.kinetics import mu_monod, mu_sigmoidal, mu_completa

FLUJO_PARAMS = dict(F_base=0.5, t_alim_inicio=2.0, t_alim_fin=24.0)

PARAMS_BASE = dict(
    mumax=0.4, Ks=0.5, Yxs=0.6, Ypx=0.3, Yxo=0.2,
    Kla=50, Cs=8, Sin=150, ms=0.001, Kd=0.02, mo=0.01,
)


# calcular_flujo

class TestCalcularFlujo:
    def test_constante_dentro_de_ventana(self):
        assert calcular_flujo(5, "Constant", **FLUJO_PARAMS) == pytest.approx(0.5)

    def test_fuera_de_ventana_es_cero_antes_y_despues(self):
        assert calcular_flujo(1, "Constant", **FLUJO_PARAMS) == 0.0
        assert calcular_flujo(30, "Constant", **FLUJO_PARAMS) == 0.0

    def test_exponencial_valor_conocido(self):
        # F = F_base * exp(0.15 * (t - t_inicio)) = 0.5 * exp(0.15*4)
        assert calcular_flujo(6, "Exponential", **FLUJO_PARAMS) == pytest.approx(
            0.911059, rel=1e-5
        )

    def test_step_antes_y_despues_del_punto_medio(self):
        # t_medio = 2 + (24-2)/2 = 13
        assert calcular_flujo(10, "Step", **FLUJO_PARAMS) == pytest.approx(0.5)
        assert calcular_flujo(20, "Step", **FLUJO_PARAMS) == pytest.approx(1.0)

    def test_lineal_interpola_entre_F_base_y_F_final(self):
        params = dict(FLUJO_PARAMS, F_lineal_fin=2.5)
        # En t_inicio debe valer F_base, en t_fin debe valer F_lineal_fin,
        # y en el punto medio, el promedio de ambos.
        assert calcular_flujo(2, "Linear", **params) == pytest.approx(0.5)
        assert calcular_flujo(24, "Linear", **params) == pytest.approx(2.5)
        assert calcular_flujo(13, "Linear", **params) == pytest.approx(1.5)

    def test_estrategia_desconocida_da_flujo_cero(self):
        # Si no matchea ninguna estrategia conocida (ni dentro ni fuera de la
        # ventana), no hay ningún "return" dentro del if-elif y la función
        # cae en el "return 0.0" final.
        assert calcular_flujo(5, "Otra", **FLUJO_PARAMS) == 0.0


# modelo_fedbatch

class TestModeloFedbatch:
    def test_valor_conocido_simple_monod(self):
        # y = [X, S, P, O2, V] = [2, 20, 1, 5, 3], t=5 (dentro de la ventana)
        dXdt, dSdt, dPdt, dOdt, dVdt = modelo_fedbatch(
            5, [2, 20, 1, 5, 3], "Simple Monod",
            estrategia="Constant", **FLUJO_PARAMS, **PARAMS_BASE
        )
        assert dXdt == pytest.approx(0.407154, rel=1e-5)
        assert dSdt == pytest.approx(20.363854, rel=1e-5)
        assert dPdt == pytest.approx(0.067480, rel=1e-5)
        assert dOdt == pytest.approx(145.244228, rel=1e-5)
        assert dVdt == pytest.approx(0.5, rel=1e-6)

    def test_dVdt_es_siempre_igual_al_flujo(self):
        # Por definición del modelo, dV/dt = F(t), sin importar el resto del estado
        y = [2, 20, 1, 5, 3]
        for t in [0, 1, 5, 13, 20, 25, 40]:
            F_esperado = calcular_flujo(t, "Constant", **FLUJO_PARAMS)
            _, _, _, _, dVdt = modelo_fedbatch(
                t, y, "Simple Monod", estrategia="Constant", **FLUJO_PARAMS, **PARAMS_BASE
            )
            assert dVdt == pytest.approx(F_esperado)

    def test_sin_alimentacion_no_hay_dilucion_de_volumen(self):
        # Fuera de la ventana de alimentación, F=0 -> no hay término de dilución
        _, _, _, _, dVdt = modelo_fedbatch(
            30, [2, 20, 1, 5, 3], "Simple Monod",
            estrategia="Constant", **FLUJO_PARAMS, **PARAMS_BASE
        )
        assert dVdt == 0.0

    def test_volumen_nunca_baja_de_epsilon(self):
        # Si V llega a 0 (o negativo por error numérico), el modelo debe
        # protegerse con V = max(1e-6, V) y no lanzar ZeroDivisionError
        try:
            modelo_fedbatch(
                5, [2, 20, 1, 5, 0], "Simple Monod",
                estrategia="Constant", **FLUJO_PARAMS, **PARAMS_BASE
            )
        except ZeroDivisionError:
            pytest.fail("modelo_fedbatch no debería dividir por cero cuando V=0")


class TestModeloFedbatchDespachoCorrectoDeCinetica:
    """Verifica que cada tipo_mu use la función de cinética correcta."""

    Y_TEST = [2, 20, 1, 5, 3]
    T_TEST = 5

    def _dXdt_esperado(self, mu):
        X = self.Y_TEST[0]
        F = calcular_flujo(self.T_TEST, "Constant", **FLUJO_PARAMS)
        V = self.Y_TEST[4]
        return (mu - PARAMS_BASE["Kd"]) * X - (F / V) * X

    def test_simple_monod_usa_mu_monod(self):
        X, S, P, O2, V = self.Y_TEST
        dXdt, *_ = modelo_fedbatch(
            self.T_TEST, self.Y_TEST, "Simple Monod",
            estrategia="Constant", **FLUJO_PARAMS, **PARAMS_BASE
        )
        mu_esperado = mu_monod(S, PARAMS_BASE["mumax"], PARAMS_BASE["Ks"])
        assert dXdt == pytest.approx(self._dXdt_esperado(mu_esperado), rel=1e-9)

    def test_sigmoidal_monod_usa_mu_sigmoidal(self):
        X, S, P, O2, V = self.Y_TEST
        dXdt, *_ = modelo_fedbatch(
            self.T_TEST, self.Y_TEST, "Sigmoidal Monod", n=3,
            estrategia="Constant", **FLUJO_PARAMS, **PARAMS_BASE
        )
        mu_esperado = mu_sigmoidal(S, PARAMS_BASE["mumax"], PARAMS_BASE["Ks"], n=3)
        assert dXdt == pytest.approx(self._dXdt_esperado(mu_esperado), rel=1e-9)

    def test_monod_con_restricciones_usa_mu_completa(self):
        X, S, P, O2, V = self.Y_TEST
        dXdt, *_ = modelo_fedbatch(
            self.T_TEST, self.Y_TEST, "Monod with restrictions", KO=0.5, KP=5.0,
            estrategia="Constant", **FLUJO_PARAMS, **PARAMS_BASE
        )
        mu_esperado = mu_completa(
            S, O2, P, PARAMS_BASE["mumax"], PARAMS_BASE["Ks"], KO=0.5, KP=5.0
        )
        assert dXdt == pytest.approx(self._dXdt_esperado(mu_esperado), rel=1e-9)