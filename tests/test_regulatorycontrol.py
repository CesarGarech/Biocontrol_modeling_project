"""
Tests unitarios para Utils/regulatory_control.py

Qué se prueba:
  1. pid_num_den: la simplificación a ganancia pura cuando Ki=Kd=0, y los
     coeficientes correctos [Kd, Kp, Ki] en el caso general.
  2. split_range_ph: que la decisión ácido/base siga el signo del error
     respecto al PASO ANTERIOR (no al setpoint actual directamente), y que
     el resultado quede recortado a [0, 14].
  3. sustrato_onoff_fedbatch: valores conocidos dentro/fuera de la ventana
     de control y por encima/debajo de S_min.
  4. PIDController: valores conocidos del término P+I-D, saturación de
     salida, y que reset() reinicie el estado interno.
  5. modelo_ph_planta: valores conocidos antes/después del escalón de D.
  6. format_tf_latex: formato correcto para 1 y 2 polos, con y sin retardo.
  7. transfer_function_response / error_function: consistencia entre ambas
     (error_function debe ser exactamente y_sim - y_meas).
"""

import pytest
import numpy as np

from Utils.regulatory_control import (
    pid_num_den,
    split_range_ph,
    sustrato_onoff_fedbatch,
    PIDController,
    modelo_ph_planta,
    transfer_function_response,
    error_function,
    format_tf_latex,
)


# pid_num_den

class TestPidNumDen:
    def test_caso_general_devuelve_coeficientes_kd_kp_ki(self):
        resultado = pid_num_den(Kp_pid=2.0, Ki_pid=1.2, Kd_pid=0.5)
        assert resultado["num"] == [0.5, 2.0, 1.2]
        assert resultado["den"] == [1, 0]
        assert resultado["simplificado"] is False

    def test_ki_y_kd_cero_se_simplifica_a_ganancia_pura(self):
        resultado = pid_num_den(Kp_pid=2.0, Ki_pid=0, Kd_pid=0)
        assert resultado["num"] == [2.0]
        assert resultado["den"] == [1]
        assert resultado["simplificado"] is True

    def test_solo_ki_cero_no_se_simplifica(self):
        # Sólo se simplifica si AMBOS (Ki y Kd) son cero, no basta con uno solo
        resultado = pid_num_den(Kp_pid=2.0, Ki_pid=0, Kd_pid=0.3)
        assert resultado["simplificado"] is False

    def test_solo_kd_cero_no_se_simplifica(self):
        resultado = pid_num_den(Kp_pid=2.0, Ki_pid=0.5, Kd_pid=0)
        assert resultado["simplificado"] is False


# split_range_ph

class TestSplitRangePh:
    T = np.array([0, 1, 2, 3, 4])
    SETPOINT = np.array([7, 7, 7, 4, 4])
    Y_ACID = np.array([8, 7.5, 7.2, 6.0, 5.0])
    Y_BASE = np.array([6, 6.5, 6.8, 3.5, 3.8])

    def test_valor_conocido_completo(self):
        y_comb, pump = split_range_ph(self.T, self.SETPOINT, self.Y_ACID, self.Y_BASE,
                                       sp_initial=7, y0_offset=0.5)
        assert y_comb == pytest.approx([7.5, 7.5, 7.2, 6.0, 5.0])
        assert list(pump) == [0, -1, -1, -1, -1]

    def test_primer_punto_usa_setpoint_mas_offset(self):
        y_comb, _ = split_range_ph(self.T, self.SETPOINT, self.Y_ACID, self.Y_BASE,
                                    sp_initial=7, y0_offset=0.5)
        assert y_comb[0] == pytest.approx(7.5)

    def test_decision_usa_el_error_del_paso_anterior_no_del_actual(self):
        # En i=1: error = setpoint[1](7) - y_combined[0](7.5) = -0.5 < 0 -> ácido
        # Esto depende de y_combined[0], NO de setpoint[0] directamente
        y_comb, pump = split_range_ph(self.T, self.SETPOINT, self.Y_ACID, self.Y_BASE,
                                       sp_initial=7, y0_offset=0.5)
        assert pump[1] == -1
        assert y_comb[1] == pytest.approx(self.Y_ACID[1])

    def test_resultado_se_recorta_entre_0_y_14(self):
        y_acid_extremo = np.array([20, 20, 20])
        y_base_extremo = np.array([-5, -5, -5])
        t = np.array([0, 1, 2])
        setpoint = np.array([7, 7, 7])
        y_comb, _ = split_range_ph(t, setpoint, y_acid_extremo, y_base_extremo,
                                    sp_initial=7, y0_offset=0)
        assert np.all(y_comb >= 0)
        assert np.all(y_comb <= 14)


# sustrato_onoff_fedbatch

class TestSustratoOnoffFedbatch:
    PARAMS_COMUNES = dict(mu_max=0.4, Ks=0.1, Y_XS=0.5, Sin=10.0, V0=1.0, Fmax=1.0,
                           S_min=1.5, S_max_ref=2.5, t_onoff_start=5.0, t_onoff_end=8.0)

    def test_dentro_de_ventana_sustrato_alto_flujo_cero(self):
        y = [1.0, 3.0, 1.0]  # S=3.0 > S_min=1.5
        dXdt, dSdt, dVdt = sustrato_onoff_fedbatch(6, y, **self.PARAMS_COMUNES)
        assert dVdt == 0.0

    def test_dentro_de_ventana_sustrato_bajo_flujo_maximo(self):
        y = [1.0, 1.0, 1.0]  # S=1.0 <= S_min=1.5
        dXdt, dSdt, dVdt = sustrato_onoff_fedbatch(6, y, **self.PARAMS_COMUNES)
        assert dVdt == pytest.approx(1.0)  # Fmax

    def test_fuera_de_ventana_flujo_siempre_cero_aunque_sustrato_sea_bajo(self):
        y = [1.0, 1.0, 1.0]  # S bajo, pero t=2 está antes de t_onoff_start=5
        _, _, dVdt = sustrato_onoff_fedbatch(2, y, **self.PARAMS_COMUNES)
        assert dVdt == 0.0
        # Tampoco después de t_onoff_end=8
        _, _, dVdt_despues = sustrato_onoff_fedbatch(10, y, **self.PARAMS_COMUNES)
        assert dVdt_despues == 0.0

    def test_valor_conocido_con_flujo_activo(self):
        y = [1.0, 1.0, 1.0]
        dXdt, dSdt, dVdt = sustrato_onoff_fedbatch(6, y, **self.PARAMS_COMUNES)
        assert dXdt == pytest.approx(-0.636364, rel=1e-5)
        assert dSdt == pytest.approx(8.272727, rel=1e-5)


# PIDController

class TestPIDController:
    def test_primer_calculo_valor_conocido(self):
        pid = PIDController(Kp=2.0, Ki=0.5, Kd=0.1, Ts=1.0, setpoint=10.0)
        # error = 10 - 0 = 10; P = 20; I += 0.5*10*1 = 5; D = 0.1*(0-0)/1 = 0
        # output = 20 + 5 - 0 = 25
        assert pid.compute(0.0) == pytest.approx(25.0)

    def test_segundo_calculo_acumula_integral_y_usa_derivada(self):
        pid = PIDController(Kp=2.0, Ki=0.5, Kd=0.1, Ts=1.0, setpoint=10.0)
        pid.compute(0.0)
        out2 = pid.compute(5.0)
        # error=5; P=10; integral=5+0.5*5*1=7.5; D=0.1*(5-0)/1=0.5
        # output = 10 + 7.5 - 0.5 = 17.0
        assert out2 == pytest.approx(17.0)

    def test_saturacion_de_salida_respeta_output_limits(self):
        pid = PIDController(Kp=10.0, Ki=0, Kd=0, Ts=1.0, setpoint=10.0, output_limits=(0, 5))
        # Sin saturar: output = 10*10 = 100, pero se recorta a max_output=5
        assert pid.compute(0.0) == 5

    def test_reset_reinicia_integral_y_prev_meas(self):
        pid = PIDController(Kp=2.0, Ki=0.5, Kd=0.1, Ts=1.0, setpoint=10.0)
        pid.compute(0.0)
        pid.compute(5.0)
        pid.reset(initial_measurement=3.0)
        assert pid.integral == 0.0
        assert pid.prev_meas == 3.0

    def test_update_setpoint_cambia_el_setpoint_usado(self):
        pid = PIDController(Kp=1.0, Ki=0, Kd=0, Ts=1.0, setpoint=10.0)
        pid.update_setpoint(20.0)
        # error = 20 - 0 = 20; output = 1.0*20 = 20
        assert pid.compute(0.0) == pytest.approx(20.0)


# modelo_ph_planta

class TestModeloPhPlanta:
    PARAM = dict(D_base=0.065, t_step=150, step_percent=20, mu_max=0.5, Ks=1.0,
                 pH_opt=5.5, pH_tol=0.5, Y_XS=0.5, Y_PX=0.3, alpha=0.1,
                 S_in=10.0, P_in=0.0, pH_in=7.0)
    Y_TEST = [0.5, 5.0, 0.0, 6.0]

    def test_antes_del_escalon_usa_D_base(self):
        _, _, _, dpHdt = modelo_ph_planta(100, self.Y_TEST, self.PARAM)
        assert dpHdt == pytest.approx(0.065, rel=1e-6)

    def test_despues_del_escalon_usa_D_incrementado(self):
        # D = D_base * (1 + step_percent/100) = 0.065 * 1.2 = 0.078
        _, _, _, dpHdt = modelo_ph_planta(200, self.Y_TEST, self.PARAM)
        assert dpHdt == pytest.approx(0.078, rel=1e-6)

    def test_valor_conocido_dXdt(self):
        dXdt, dSdt, dPdt, dpHdt = modelo_ph_planta(100, self.Y_TEST, self.PARAM)
        assert dXdt == pytest.approx(0.093861, rel=1e-5)
        assert dSdt == pytest.approx(0.072279, rel=1e-5)


# format_tf_latex

class TestFormatTfLatex:
    def test_un_polo_sin_retardo(self):
        resultado = format_tf_latex([2.5, 10.0], n_poles=1, has_delay=False)
        assert resultado == r"G(s) = \frac{2.5000}{10.0000s + 1} "

    def test_dos_polos_con_retardo(self):
        resultado = format_tf_latex([2.5, 10.0, 0.7, 1.5], n_poles=2, has_delay=True)
        assert "100.0000s^2" in resultado
        assert "14.0000s" in resultado
        assert "e^{-1.50s}" in resultado

    def test_retardo_muy_pequeno_no_se_muestra(self):
        # has_delay=True pero delay <= 0.01 -> no debe aparecer el término e^{-...}
        resultado = format_tf_latex([2.5, 10.0, 0.005], n_poles=1, has_delay=True)
        assert "e^{" not in resultado


# transfer_function_response / error_function

class TestTransferFunctionResponse:
    def test_error_function_es_diferencia_exacta(self):
        t = np.linspace(0, 20, 50)
        u = np.ones_like(t)
        y_meas = np.zeros_like(t)
        params = [2.0, 5.0]
        residuos = error_function(params, t, u, y_meas, n_poles=1, has_delay=False)
        y_sim = transfer_function_response(t, u, params, n_poles=1, has_delay=False)
        assert residuos == pytest.approx(y_sim - y_meas)

    def test_respuesta_tiende_a_K_veces_entrada_en_estado_estacionario(self):
        # Para un sistema de primer orden K/(tau*s+1) con entrada escalón
        # unitario, y(t->inf) debe tender a K
        t = np.linspace(0, 200, 500)  # tiempo largo vs tau=5
        u = np.ones_like(t)
        K = 3.0
        y_sim = transfer_function_response(t, u, [K, 5.0], n_poles=1, has_delay=False)
        assert y_sim[-1] == pytest.approx(K, rel=1e-2)