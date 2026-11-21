"""
Tests unitarios para models.py -> modelo_continuo

Qué se prueba:
  1. modelo_continuo: un valor calculado a mano (regresión), para cada
     tipo_mu (igual que en el modelo fed-batch).
  2. Que en estado estacionario teórico (mu = D, Kd=0) dXdt sea exactamente
     cero
  3. Que un tipo_mu desconocido lance ValueError.
  4. Que cada tipo_mu despache al modelo cinético correcto, igual que en
     el modelo fed-batch.

"""

import pytest

from Utils.models import modelo_continuo
from Utils.kinetics import mu_monod, mu_sigmoidal, mu_completa

PARAMS_BASE = dict(
    mumax=0.3, Ks=0.1, Yxs=0.5, Ypx=0.3, Yxo=0.3,
    Kla=20.0, Cs=8.0, ms=0.005, Kd=0.005, mo=0.05,
    Sin=50.0, D=0.1,
)


# modelo_continuo

class TestModeloContinuo:
    def test_valor_conocido_simple_monod(self):
        # y = [X, S, P, O2] = [1, 20, 0, 5]
        dXdt, dSdt, dPdt, dOdt = modelo_continuo(
            5, [1, 20, 0, 5], "Simple Monod", **PARAMS_BASE
        )
        assert dXdt == pytest.approx(0.193507, rel=1e-5)
        assert dSdt == pytest.approx(2.397985, rel=1e-5)
        assert dPdt == pytest.approx(0.089552, rel=1e-5)
        assert dOdt == pytest.approx(58.454975, rel=1e-5)

    def test_tipo_mu_invalido_lanza_error(self):
        with pytest.raises(ValueError):
            modelo_continuo(5, [1, 20, 0, 5], "Modelo que no existe", **PARAMS_BASE)

    def test_estado_estacionario_teorico_dXdt_es_cero(self):
        # Condición clásica de quimiostato: sin decaimiento (Kd=0),
        # en estado estacionario mu = D. Si armamos S tal que mu_monod(S)=D,
        # dXdt debe dar exactamente 0 (independiente de X).
        params = dict(PARAMS_BASE, Kd=0.0)
        mumax, Ks, D = params["mumax"], params["Ks"], params["D"]
        S_estacionario = D * Ks / (mumax - D)

        dXdt, *_ = modelo_continuo(0, [1.0, S_estacionario, 0, 5], "Simple Monod", **params)
        assert dXdt == pytest.approx(0.0, abs=1e-9)

    def test_dOdt_positivo_cuando_O2_muy_por_debajo_de_saturacion(self):
        # Si O2 está muy por debajo de Cs, el término de transferencia
        # Kla*(Cs-O2) domina y dOdt debería ser positivo (el O2 sube)
        dXdt, dSdt, dPdt, dOdt = modelo_continuo(
            0, [0.1, 20, 0, 0.1], "Simple Monod", **PARAMS_BASE
        )
        assert dOdt > 0


class TestModeloContinuoDespachoCorrectoDeCinetica:
    """Verifica que cada tipo_mu use la función de cinética correcta."""

    Y_TEST = [1, 20, 0, 5]
    T_TEST = 5

    def _dXdt_esperado(self, mu):
        X = self.Y_TEST[0]
        return mu * X - PARAMS_BASE["Kd"] * X - PARAMS_BASE["D"] * X

    def test_simple_monod_usa_mu_monod(self):
        X, S, P, O2 = self.Y_TEST
        dXdt, *_ = modelo_continuo(self.T_TEST, self.Y_TEST, "Simple Monod", **PARAMS_BASE)
        mu_esperado = mu_monod(S, PARAMS_BASE["mumax"], PARAMS_BASE["Ks"])
        assert dXdt == pytest.approx(self._dXdt_esperado(mu_esperado), rel=1e-9)

    def test_sigmoidal_monod_usa_mu_sigmoidal(self):
        X, S, P, O2 = self.Y_TEST
        dXdt, *_ = modelo_continuo(
            self.T_TEST, self.Y_TEST, "Sigmoidal Monod", n=3, **PARAMS_BASE
        )
        mu_esperado = mu_sigmoidal(S, PARAMS_BASE["mumax"], PARAMS_BASE["Ks"], n=3)
        assert dXdt == pytest.approx(self._dXdt_esperado(mu_esperado), rel=1e-9)

    def test_monod_con_restricciones_usa_mu_completa(self):
        X, S, P, O2 = self.Y_TEST
        dXdt, *_ = modelo_continuo(
            self.T_TEST, self.Y_TEST, "Monod with restrictions", KO=0.5, KP=5.0, **PARAMS_BASE
        )
        mu_esperado = mu_completa(
            S, O2, P, PARAMS_BASE["mumax"], PARAMS_BASE["Ks"], KO=0.5, KP=5.0
        )
        assert dXdt == pytest.approx(self._dXdt_esperado(mu_esperado), rel=1e-9)