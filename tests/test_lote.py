"""
Tests unitarios para tests/models.py -> modelo_lote
(lógica del reactor batch usada en Pages/lote.py)

Se prueba:
  1. Un valor calculado a mano (regresión: si cambias la ecuación, esto avisa).
  2. Que se agote el sustrato correctamente (S<=0 -> dSdt=0, aunque la fórmula
     sin el "clamp" daría otro valor).
  3. Que cada tipo_mu despache al modelo cinético correcto (comparando contra
     las funciones de Utils/kinetics.py, que ya están testeadas aparte).
  4. Casos límite físicos (X=0 -> no hay generación ni consumo).

"""

import pytest

from Utils.models import modelo_lote
from Utils.kinetics import mu_monod, mu_sigmoidal, mu_completa

PARAMS_BASE = dict(
    mumax=0.5, Ks=2, Yxs=0.5, Ypx=0.3, Yxo=0.3,
    Kla=20, Cs=8, ms=0.005, Kd=0.005, mo=0.05,
)


class TestModeloLoteSimpleMonod:
    def test_valor_conocido(self):
        # y = [X, S, P, O2] = [1, 10, 0, 5]
        dXdt, dSdt, dPdt, dOdt = modelo_lote(
            0, [1, 10, 0, 5], "Simple Monod", **PARAMS_BASE
        )
        assert dXdt == pytest.approx(0.411667, rel=1e-5)
        assert dSdt == pytest.approx(-0.838333, rel=1e-5)
        assert dPdt == pytest.approx(0.125, rel=1e-5)
        assert dOdt == pytest.approx(58.561111, rel=1e-5)

    def test_sustrato_agotado_no_sigue_bajando(self):
        # Con S=0 el "clamp" del modelo debe forzar dSdt=0
        _, dSdt, _, _ = modelo_lote(0, [1, 0, 0, 5], "Simple Monod", **PARAMS_BASE)
        assert dSdt == 0.0

    def test_biomasa_cero_no_hay_generacion_ni_consumo(self):
        # X=0 -> mu*X=0 en todos los términos que dependen de X
        dXdt, dSdt, dPdt, _ = modelo_lote(0, [0, 10, 0, 5], "Simple Monod", **PARAMS_BASE)
        assert dXdt == pytest.approx(0.0, abs=1e-9)
        assert dPdt == pytest.approx(0.0, abs=1e-9)
        # dSdt sigue teniendo el término de mantenimiento -ms*X, que también es 0 si X=0
        assert dSdt == pytest.approx(0.0, abs=1e-9)


class TestModeloLoteDespachoCorrectoDeCinetica:
    """Verifica que cada tipo_mu use la función de cinética correcta."""

    def test_simple_monod_usa_mu_monod(self):
        X, S, P, O2 = 1.5, 8, 2, 4
        dXdt, *_ = modelo_lote(0, [X, S, P, O2], "Simple Monod", **PARAMS_BASE)
        mu_esperado = mu_monod(S, PARAMS_BASE["mumax"], PARAMS_BASE["Ks"])
        dXdt_esperado = mu_esperado * X - PARAMS_BASE["Kd"] * X
        assert dXdt == pytest.approx(dXdt_esperado, rel=1e-9)

    def test_sigmoidal_monod_usa_mu_sigmoidal(self):
        X, S, P, O2 = 1.5, 8, 2, 4
        dXdt, *_ = modelo_lote(0, [X, S, P, O2], "Sigmoidal Monod", n=2, **PARAMS_BASE)
        mu_esperado = mu_sigmoidal(S, PARAMS_BASE["mumax"], PARAMS_BASE["Ks"], n=2)
        dXdt_esperado = mu_esperado * X - PARAMS_BASE["Kd"] * X
        assert dXdt == pytest.approx(dXdt_esperado, rel=1e-9)

    def test_monod_con_restricciones_usa_mu_completa(self):
        X, S, P, O2 = 1.5, 8, 2, 4
        dXdt, *_ = modelo_lote(
            0, [X, S, P, O2], "Monod with restrictions", KO=0.5, KP=0.5, **PARAMS_BASE
        )
        mu_esperado = mu_completa(
            S, O2, P, PARAMS_BASE["mumax"], PARAMS_BASE["Ks"], KO=0.5, KP=0.5
        )
        dXdt_esperado = mu_esperado * X - PARAMS_BASE["Kd"] * X
        assert dXdt == pytest.approx(dXdt_esperado, rel=1e-9)