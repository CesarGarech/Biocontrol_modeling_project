"""
Tests unitarios para Utils/kinetics.py

Se prueba:
  1. Un valor calculado a mano (regresión: si cambias la fórmula, esto avisa).
  2. Casos límite físicos (S=0 -> mu=0, S enorme -> mu~mumax, etc).
  3. Que mu nunca sea negativo.
  4. Que la versión CasADi (_rto) dé el MISMO resultado que la versión
     normal para el mismo input (evita que se desincronicen las dos
     implementaciones con el tiempo).

"""

import pytest

from Utils.kinetics import (
    mu_monod,
    mu_sigmoidal,
    mu_completa,
    aiba,
    mu_fermentacion,
)

try:
    import casadi as ca
    from Utils.kinetics import (
        mu_fermentacion_rto,
        mu_monod_rto,
        mu_sigmoidal_rto,
        mu_completa_rto,
    )
    HAS_CASADI = True
except ImportError:
    HAS_CASADI = False

requiere_casadi = pytest.mark.skipif(not HAS_CASADI, reason="casadi no está instalado")


def eval_casadi(expr):
    if HAS_CASADI and isinstance(expr, (ca.SX, ca.MX)):
        return float(ca.DM(expr))
    return float(expr)


class TestMuMonod:
    def test_valor_conocido(self):
        assert mu_monod(S=10, mumax=0.5, Ks=2) == pytest.approx(0.41667, rel=1e-4)

    def test_sustrato_cero(self):
        assert mu_monod(S=0, mumax=0.5, Ks=2) == 0.0

    def test_sustrato_muy_alto_tiende_a_mumax(self):
        assert mu_monod(S=1e6, mumax=0.5, Ks=2) == pytest.approx(0.5, rel=1e-4)

    def test_no_negativo(self):
        assert mu_monod(S=5, mumax=0.5, Ks=2) >= 0

    def test_mu_igual_a_mumax_medio_cuando_S_igual_Ks(self):
        assert mu_monod(S=2, mumax=0.5, Ks=2) == pytest.approx(0.25, rel=1e-6)

    def test_returns_float(self):
        assert isinstance(mu_monod(S=1.0, mumax=0.4, Ks=0.1), float)


class TestMuSigmoidal:
    def test_n_igual_1_equivale_a_monod(self):
        val_sigmoidal = mu_sigmoidal(S=10, mumax=0.5, Ks=2, n=1)
        val_monod = mu_monod(S=10, mumax=0.5, Ks=2)
        assert val_sigmoidal == pytest.approx(val_monod, rel=1e-9)

    def test_sustrato_cero(self):
        assert mu_sigmoidal(S=0, mumax=0.5, Ks=2, n=2) == 0.0

    def test_efecto_cooperativo_reduce_mu_a_sustrato_bajo(self):
        S = 0.05
        mu_n1 = mu_sigmoidal(S, 0.5, 0.1, n=1)
        mu_n2 = mu_sigmoidal(S, 0.5, 0.1, n=2)
        assert mu_n2 < mu_n1

    def test_sustrato_alto_tiende_a_mumax(self):
        assert mu_sigmoidal(S=1e6, mumax=0.5, Ks=2, n=2) == pytest.approx(0.5, rel=1e-3)

    def test_no_negativo(self):
        assert mu_sigmoidal(S=5, mumax=0.5, Ks=2, n=2) >= 0


class TestMuCompleta:
    def test_valor_conocido(self):
        mu = mu_completa(S=10, O2=5, P=1, mumax=0.5, Ks=2, KO=1, KP=10)
        esperado = 0.5 * (10 / (2 + 10)) * (5 / (1 + 5)) * (10 / (10 + 1))
        assert mu == pytest.approx(esperado, rel=1e-9)

    def test_sin_sustrato_mu_es_cero(self):
        assert mu_completa(S=0, O2=5, P=1, mumax=0.5, Ks=2, KO=1, KP=10) == 0.0

    def test_sin_oxigeno_mu_es_cero(self):
        assert mu_completa(S=10, O2=0, P=1, mumax=0.5, Ks=2, KO=1, KP=10) == 0.0

    def test_producto_alto_inhibe_fuertemente(self):
        mu_bajo_P = mu_completa(S=10, O2=5, P=1, mumax=0.5, Ks=2, KO=1, KP=10)
        mu_alto_P = mu_completa(S=10, O2=5, P=50, mumax=0.5, Ks=2, KO=1, KP=10)
        assert mu_alto_P < mu_bajo_P

    def test_producto_igual_a_KP_da_factor_de_inhibicion_medio(self):
        mumax, Ks, KO, KP = 0.5, 0.01, 0.01, 10.0
        S, O2, P = 100.0, 100.0, KP
        assert mu_completa(S, O2, P, mumax, Ks, KO, KP) == pytest.approx(mumax * 0.5, rel=1e-3)

    def test_no_negativo(self):
        assert mu_completa(S=10, O2=5, P=1, mumax=0.5, Ks=2, KO=1, KP=10) >= 0


class TestAiba:
    def test_valor_conocido(self):
        mu = aiba(mumax=0.5, I=5, Ki=2, KiL=20)
        esperado = 0.5 * (5 / (2 + 5 + (25 / 20)))
        assert mu == pytest.approx(esperado, rel=1e-9)

    def test_existe_un_maximo_a_concentracion_intermedia(self):
        mu_bajo = aiba(mumax=0.5, I=0.5, Ki=2, KiL=20)
        mu_medio = aiba(mumax=0.5, I=6, Ki=2, KiL=20)
        mu_alto = aiba(mumax=0.5, I=100, Ki=2, KiL=20)
        assert mu_medio > mu_bajo
        assert mu_medio > mu_alto

    def test_inhibidor_cero(self):
        assert aiba(mumax=0.5, I=0, Ki=2, KiL=20) == 0.0


class TestMuFermentacion:
    PARAMS = dict(
        mumax_aerob=0.4, Ks_aerob=1.0, KO_aerob=0.5,
        mumax_anaerob=0.3, Ks_anaerob=2.0, KiS_anaerob=150.0,
        KP_anaerob=90.0, n_p=1.0,
        KO_inhib_anaerob=0.1,
    )

    def test_no_negativo_en_condiciones_normales(self):
        mu = mu_fermentacion(S=20, P=10, O2=5, **self.PARAMS)
        assert mu >= 0

    def test_sin_sustrato_mu_cercano_a_cero(self):
        mu = mu_fermentacion(S=0, P=0, O2=5, **self.PARAMS)
        assert mu == pytest.approx(0.0, abs=1e-6)

    def test_producto_por_encima_del_critico_anula_componente_anaerobia(self):
        mu_con_P_alto = mu_fermentacion(S=20, P=200, O2=5, **self.PARAMS)
        mu1_esperado = 0.4 * (20 / (1.0 + 20)) * (5 / (0.5 + 5))
        assert mu_con_P_alto == pytest.approx(mu1_esperado, rel=1e-6)

    def test_alto_oxigeno_inhibe_componente_anaerobia_efecto_pasteur(self):
        mu_con_inhib = mu_fermentacion(S=20, P=5, O2=50, **self.PARAMS)
        params_sin_inhib = dict(self.PARAMS, KO_inhib_anaerob=1e9)
        mu_sin_inhib = mu_fermentacion(S=20, P=5, O2=50, **params_sin_inhib)
        assert mu_sin_inhib >= mu_con_inhib


@requiere_casadi
class TestConsistenciaCasadi:
    def test_monod_vs_monod_rto(self):
        val_normal = mu_monod(S=10, mumax=0.5, Ks=2)
        val_rto = eval_casadi(mu_monod_rto(S=10, mumax=0.5, Ks=2))
        assert val_rto == pytest.approx(val_normal, rel=1e-6)

    def test_sigmoidal_vs_sigmoidal_rto(self):
        val_normal = mu_sigmoidal(S=10, mumax=0.5, Ks=2, n=2)
        val_rto = eval_casadi(mu_sigmoidal_rto(S=10, mumax=0.5, Ks=2, n=2))
        assert val_rto == pytest.approx(val_normal, rel=1e-6)

    def test_completa_vs_completa_rto(self):
        # mu_completa usa el nombre de parámetro "KP", pero mu_completa_rto
        # usa "KP_gen" -- son nombres distintos para el mismo concepto en
        # tu código real, hay que respetar cada firma tal cual es.
        val_normal = mu_completa(S=10, O2=5, P=1, mumax=0.5, Ks=2, KO=1, KP=10)
        val_rto = eval_casadi(mu_completa_rto(S=10, O2=5, P=1, mumax=0.5, Ks=2, KO=1, KP_gen=10))
        assert val_rto == pytest.approx(val_normal, rel=1e-6)

    def test_fermentacion_vs_fermentacion_rto_modelo_mixto(self):
        params = TestMuFermentacion.PARAMS
        val_normal = mu_fermentacion(S=20, P=10, O2=5, **params)
        val_rto = eval_casadi(mu_fermentacion_rto(S=20, P=10, O2=5, **params, considerar_O2=None))
        assert val_rto == pytest.approx(val_normal, rel=1e-6)

    def test_fermentacion_rto_switch_solo_aerobio(self):
        params = TestMuFermentacion.PARAMS
        val_rto = eval_casadi(mu_fermentacion_rto(S=20, P=10, O2=5, **params, considerar_O2=True))
        esperado = 0.4 * (20 / (1.0 + 20)) * (5 / (0.5 + 5))
        assert val_rto == pytest.approx(esperado, rel=1e-6)

    def test_fermentacion_rto_aerobio_mas_anaerobio_igual_a_mixto(self):
        params = TestMuFermentacion.PARAMS
        mu_aerob = eval_casadi(mu_fermentacion_rto(S=20, P=10, O2=5, **params, considerar_O2=True))
        mu_anaerob = eval_casadi(mu_fermentacion_rto(S=20, P=10, O2=5, **params, considerar_O2=False))
        mu_mixto = eval_casadi(mu_fermentacion_rto(S=20, P=10, O2=5, **params, considerar_O2=None))
        assert mu_aerob + mu_anaerob == pytest.approx(mu_mixto, rel=1e-6)