"""
Tests unitarios para Utils/advanced_control.py

Qué se prueba:
  1. collocation_matrices: propiedades matemáticas conocidas de la
     colocación ortogonal (tau_root[0]=0, y que los pesos de cuadratura
     D sumen 1.0 -- propiedad exacta de las bases de Lagrange).
  2. radau_coefficients: los coeficientes fijos exactos para d=2.
  3. ekf_predict_covariance / ekf_update: un caso de Kalman 1D calculado
     a mano, con la fórmula clásica de la ganancia de Kalman.
  4. lmpc_prediction_matrices: un sistema integrador simple (x[k+1]=x[k]+u[k])
     donde F y Phi tienen una forma conocida y fácil de verificar a mano.
  5. safe_trimf_points: orden correcto y comportamiento del caso degenerado.
  6. ph_output_modifier / temp_output_modifier / substrate_adjusted_feed:
     casos conocidos de la lógica de reglas difusas.
"""

import pytest
import numpy as np

from Utils.advanced_control import (
    radau_coefficients,
    ekf_predict_covariance,
    ekf_update,
    lmpc_prediction_matrices,
    safe_trimf_points,
    ph_output_modifier,
    temp_output_modifier,
    substrate_adjusted_feed,
)

try:
    import casadi as ca
    from Utils.advanced_control import collocation_matrices
    HAS_CASADI = True
except ImportError:
    HAS_CASADI = False

requiere_casadi = pytest.mark.skipif(not HAS_CASADI, reason="casadi no está instalado")


# collocation_matrices

@requiere_casadi
class TestCollocationMatrices:
    def test_tau_root_empieza_en_cero(self):
        tau_root, C, D = collocation_matrices(3, 'legendre')
        assert tau_root[0] == 0.0

    def test_tau_root_tiene_m_mas_1_puntos(self):
        tau_root, C, D = collocation_matrices(3, 'legendre')
        assert len(tau_root) == 4

    def test_pesos_de_cuadratura_suman_uno(self):
        # Propiedad matemática exacta: la suma de las bases de Lagrange es
        # la función constante 1, así que la integral (los pesos D) suma 1.
        for m in [1, 2, 3]:
            _, _, D = collocation_matrices(m, 'legendre')
            assert D.sum() == pytest.approx(1.0, abs=1e-9)

    def test_matrices_tienen_la_forma_correcta(self):
        tau_root, C, D = collocation_matrices(2, 'radau')
        assert C.shape == (3, 3)
        assert D.shape == (3,)


# radau_coefficients

class TestRadauCoefficients:
    def test_valores_conocidos_d2(self):
        C, D = radau_coefficients(2)
        assert np.allclose(C, [[-2.0, 2.0], [1.5, -4.5], [0.5, 2.5]])
        assert np.allclose(D, [0.0, 0.0, 1.0])

    def test_d_distinto_de_2_lanza_error(self):
        with pytest.raises(NotImplementedError):
            radau_coefficients(3)


# ekf_predict_covariance / ekf_update

class TestEKF:
    def test_prediccion_de_covarianza_sistema_1d(self):
        # P_pred = Fk*P_est*Fk^T + Q, con Fk=1: P_pred = P_est + Q
        P_pred = ekf_predict_covariance(np.array([[1.0]]), np.array([[1.0]]), np.array([[0.1]]))
        assert np.allclose(P_pred, [[1.1]])

    def test_actualizacion_valor_conocido_kalman_1d(self):
        # Caso clásico de Kalman 1D: x_pred=0, P_pred=1.1, medición z=1, R=0.1
        # Kk = P_pred/(P_pred+R) = 1.1/1.2 = 0.91666...
        x_pred = np.array([[0.0]])
        P_pred = np.array([[1.1]])
        h_pred = np.array([[0.0]])
        Hk = np.array([[1.0]])
        R = np.array([[0.1]])
        z_meas = np.array([[1.0]])

        x_upd, P_upd, Kk = ekf_update(x_pred, P_pred, z_meas, h_pred, Hk, R)

        assert np.allclose(Kk, [[1.1 / 1.2]], rtol=1e-6)
        assert np.allclose(x_upd, [[1.1 / 1.2]], rtol=1e-6)  # x_pred + Kk*(1-0)
        assert np.allclose(P_upd, [[(1 - 1.1 / 1.2) * 1.1]], rtol=1e-6)

    def test_medicion_perfecta_reduce_covarianza(self):
        # Con una medición (R pequeño), la covarianza posterior debe ser
        # menor que la covarianza predicha -- el filtro "aprende".
        x_pred = np.array([[5.0]])
        P_pred = np.array([[2.0]])
        h_pred = np.array([[5.0]])
        Hk = np.array([[1.0]])
        R = np.array([[0.01]])
        z_meas = np.array([[5.0]])

        _, P_upd, _ = ekf_update(x_pred, P_pred, z_meas, h_pred, Hk, R)
        assert P_upd[0, 0] < P_pred[0, 0]

    def test_innovacion_cero_no_cambia_el_estado(self):
        # Si la medición coincide exactamente con lo predicho, x_upd == x_pred
        x_pred = np.array([[3.0]])
        P_pred = np.array([[1.0]])
        h_pred = np.array([[3.0]])
        Hk = np.array([[1.0]])
        R = np.array([[0.5]])
        z_meas = np.array([[3.0]])

        x_upd, _, _ = ekf_update(x_pred, P_pred, z_meas, h_pred, Hk, R)
        assert x_upd == pytest.approx(x_pred)


# lmpc_prediction_matrices

class TestLmpcPredictionMatrices:
    def test_sistema_integrador_simple(self):
        # x[k+1] = x[k] + u[k], y = x -> caso fácil de verificar a mano
        Ad = np.array([[1.0]])
        Bd = np.array([[1.0]])
        Cd = np.array([[1.0]])
        F, Phi = lmpc_prediction_matrices(Ad, Bd, Cd, N=2, M=2)

        # F: cómo el estado inicial x0 se propaga (siempre presente, Ad=1)
        assert F.flatten() == pytest.approx([1.0, 1.0, 1.0])

        # Phi: y0 no depende de ningún control; y1 depende sólo de u0;
        # y2 depende de u0 + u1 (el integrador acumula)
        assert np.allclose(Phi, [[0, 0], [1, 0], [1, 1]])

    def test_dimensiones_correctas(self):
        Ad = np.eye(2)
        Bd = np.eye(2)
        Cd = np.eye(2)
        F, Phi = lmpc_prediction_matrices(Ad, Bd, Cd, N=3, M=2)
        assert F.shape == (2 * 4, 2)     # ny*(N+1) x nx
        assert Phi.shape == (2 * 4, 2 * 2)  # ny*(N+1) x nu*M

    def test_horizonte_de_control_menor_a_prediccion_congela_el_ultimo_control(self):
        # Con M=1 (un solo control libre), todos los pasos usan el mismo u0
        Ad = np.array([[1.0]])
        Bd = np.array([[1.0]])
        Cd = np.array([[1.0]])
        F, Phi = lmpc_prediction_matrices(Ad, Bd, Cd, N=3, M=1)
        # y3 = x0 + u0+u0+u0 = x0 + 3*u0 (u congelado en u0 para k>=M)
        assert Phi.flatten()[-1] == pytest.approx(3.0)


# safe_trimf_points

class TestSafeTrimfPoints:
    def test_ordena_los_puntos(self):
        assert safe_trimf_points(0.5, 0.2, 0.8) == (0.2, 0.5, 0.8)

    def test_caso_degenerado_a_igual_c(self):
        a, b, c = safe_trimf_points(1.0, 1.0, 1.0)
        assert a != c
        assert c == pytest.approx(a + 0.01)

    def test_con_max_val_recorta_y_ordena(self):
        resultado = safe_trimf_points(0.2, 5.0, 8.0, max_val=1.0)
        assert resultado == [0.2, 1.0, 1.0]


# Reglas difusas: pH

class TestPhOutputModifier:
    def test_baja_influencia_no_modifica_nada(self):
        assert ph_output_modifier('very_high', 'strong_acid', sub_inf=0.1) == 'strong_acid'

    def test_influencia_media_reduce_accion_fuerte_con_sustrato_alto(self):
        assert ph_output_modifier('high', 'strong_acid', sub_inf=0.5) == 'mild_acid'

    def test_influencia_media_no_afecta_sustrato_bajo(self):
        assert ph_output_modifier('low', 'strong_acid', sub_inf=0.5) == 'strong_acid'

    def test_influencia_alta_con_sustrato_muy_alto_siempre_neutral(self):
        assert ph_output_modifier('very_high', 'strong_acid', sub_inf=0.9) == 'neutral'
        assert ph_output_modifier('very_high', 'mild_base', sub_inf=0.9) == 'neutral'


# Reglas difusas: temperatura

class TestTempOutputModifier:
    def test_baja_influencia_no_modifica_nada(self):
        assert temp_output_modifier('very_high', 'strong_heating', sub_inf=0.1) == 'strong_heating'

    def test_influencia_alta_sustrato_muy_alto_nunca_calienta(self):
        assert temp_output_modifier('very_high', 'strong_heating', sub_inf=0.9) == 'neutral'
        assert temp_output_modifier('very_high', 'mild_heating', sub_inf=0.9) == 'neutral'

    def test_influencia_alta_sustrato_muy_alto_neutral_pasa_a_enfriar(self):
        # Más calor metabólico esperado -> incluso "neutral" se vuelve enfriamiento leve
        assert temp_output_modifier('very_high', 'neutral', sub_inf=0.9) == 'mild_cooling'


# Reglas difusas: alimentación de sustrato

class TestSubstrateAdjustedFeed:
    def test_error_muy_negativo_siempre_sin_alimentacion(self):
        assert substrate_adjusted_feed('very_negative', 'very_low') == 'none'
        assert substrate_adjusted_feed('very_negative', 'high') == 'none'

    def test_nivel_muy_alto_siempre_sin_alimentacion_sin_importar_error(self):
        assert substrate_adjusted_feed('very_positive', 'very_high') == 'none'

    def test_error_positivo_y_nivel_bajo_aumenta_la_alimentacion(self):
        # base_feed para 'positive' es 'medium'; con nivel bajo y error positivo,
        # sube un escalón
        resultado = substrate_adjusted_feed('positive', 'very_low')
        assert resultado == 'high'

    def test_nivel_alto_reduce_la_alimentacion_dos_escalones(self):
        # base_feed para 'very_positive' es 'high' (índice 4); nivel alto
        # reduce 2 escalones -> índice 2 -> 'low'
        resultado = substrate_adjusted_feed('very_positive', 'high')
        assert resultado == 'low'