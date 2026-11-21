"""
Utils/regulatory_control.py

Lógica pura (sin Streamlit) extraída de las páginas de control regulatorio:
- reg_temperatura.py / reg_ph.py / reg_oxigeno.py: construcción del
  controlador PID como función de transferencia.
- reg_ph.py: lógica de decisión de gama partida (split-range).
- reg_feed_onoff.py: modelo ODE fed-batch con control on-off por ventana
  de tiempo.
- reg_cascada_oxigeno.py: clase PIDController.
- ph_identification_page (identificación de sistemas): modelo de planta
  no lineal, formato de función de transferencia identificada, y
  respuesta de un modelo de función de transferencia ante una entrada.
"""

import numpy as np
from scipy.signal import TransferFunction, lsim


# PID como función de transferencia (temperatura / pH / oxígeno)

def pid_num_den(Kp_pid, Ki_pid, Kd_pid):
    """
    Replica exactamente la lógica de construcción del controlador PID en
    reg_temperatura.py / reg_ph.py / reg_oxigeno.py
    """
    if Ki_pid == 0 and Kd_pid == 0:
        return {"num": [Kp_pid], "den": [1], "simplificado": True}
    return {"num": [Kd_pid, Kp_pid, Ki_pid], "den": [1, 0], "simplificado": False}


# Lógica de gama partida (split-range) para control de pH

def split_range_ph(t, setpoint, y_acid_resp, y_base_resp, sp_initial, y0_offset):
    """
    Replica exactamente el bucle de gama partida (split-range) de
    regulatorio_ph_page()
    """
    t = np.asarray(t)
    setpoint = np.asarray(setpoint)
    y_acid_resp = np.asarray(y_acid_resp)
    y_base_resp = np.asarray(y_base_resp)

    y_combined = np.zeros_like(t, dtype=float)
    pump_active = np.zeros_like(t, dtype=float)

    y_combined[0] = sp_initial + y0_offset

    for i in range(1, len(t)):
        error_ph = setpoint[i] - y_combined[i - 1]
        if error_ph < 0:  # pH > Setpoint --> Necesita ÁCIDO
            y_combined[i] = y_acid_resp[i]
            pump_active[i] = -1
        else:  # pH <= Setpoint --> Necesita BASE
            y_combined[i] = y_base_resp[i]
            pump_active[i] = 1

    y_combined = np.clip(y_combined, 0, 14)
    return y_combined, pump_active


# Modelo ODE fed-batch con control on-off por ventana de tiempo

def sustrato_onoff_fedbatch(t, y, mu_max, Ks, Y_XS, Sin, V0, Fmax, S_min, S_max_ref,
                             t_onoff_start, t_onoff_end):
    """
    Replica exactamente la función 'sustrato_onoff_fedbatch_py' de reg_feed_onoff.py.
    """
    X, S, V = y
    X = max(1e-9, X)
    S = max(0.0, S)
    V = max(1e-6, V)
    mu = mu_max * (S / (Ks + S)) if (Ks + S) > 1e-9 else 0
    mu = max(0, mu)

    F = 0.0
    if t >= t_onoff_start and t < t_onoff_end:
        if S <= S_min:
            F = Fmax
    F = max(0, F)

    D = F / V
    dXdt = mu * X - D * X
    dSdt = -(mu / Y_XS) * X + D * (Sin - S)
    dVdt = F
    return [dXdt, dSdt, dVdt]


# Clase PID (control en cascada)

class PIDController:
    """
    Replica exactamente la clase 'PIDController' de reg_cascada_oxigeno.py:
    un PID discreto con derivada sobre la medición y saturación de salida 
    como anti-windup básico.
    """

    def __init__(self, Kp, Ki, Kd, Ts, setpoint=0, output_limits=(None, None)):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.Ts = Ts
        self.setpoint = setpoint

        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_meas = 0.0

        self.min_output, self.max_output = output_limits

    def compute(self, measured_value):
        error = self.setpoint - measured_value

        proportional = self.Kp * error
        self.integral += self.Ki * error * self.Ts

        derivative = 0.0
        if self.Ts > 1e-9:
            derivative = self.Kd * (measured_value - self.prev_meas) / self.Ts

        output = proportional + self.integral - derivative

        self.prev_error = error
        self.prev_meas = measured_value

        if self.min_output is not None:
            output = max(self.min_output, output)
        if self.max_output is not None:
            output = min(self.max_output, output)

        return output

    def update_setpoint(self, new_setpoint):
        self.setpoint = new_setpoint

    def reset(self, initial_measurement=0):
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_meas = initial_measurement


# Identificación de sistemas (modelo de planta y ajuste de FT)

def modelo_ph_planta(t, y, param):
    """
    Replica exactamente la función 'modelo_ph_planta' de la página de
    identificación de sistemas de pH.
    """
    X, S, P, pH = y[0], y[1], y[2], y[3]
    if t < param['t_step']:
        D = param['D_base']
    else:
        D = param['D_base'] * (1 + param['step_percent'] / 100.0)

    f_pH = np.exp(-((pH - param['pH_opt']) ** 2) / (2 * param['pH_tol'] ** 2))
    mu = param['mu_max'] * (S / (param['Ks'] + S)) * f_pH

    dXdt = (mu - D) * X
    dSdt = D * (param['S_in'] - S) - (1 / param['Y_XS']) * mu * X
    dPdt = D * (param['P_in'] - P) + param['Y_PX'] * mu * X
    dpHdt = -param['alpha'] * P + D * (param['pH_in'] - pH)

    return [dXdt, dSdt, dPdt, dpHdt]


def transfer_function_response(t, u, params, n_poles, has_delay):
    """
    Replica exactamente la función 'transfer_function_response' de la
    página de identificación de sistemas
    """
    K = params[0]
    tau = params[1]

    if n_poles == 2:
        zeta = params[2]
        den = [tau ** 2, 2 * zeta * tau, 1]
    else:
        den = [tau, 1]

    num = [K]
    delay = params[-1] if has_delay else 0.0

    sys = TransferFunction(num, den)
    t_delayed = np.maximum(0, t - delay)
    u_delayed = np.interp(t_delayed, t, u)
    _, y_sim, _ = lsim(sys, U=u_delayed, T=t, interp=False)
    return y_sim


def error_function(params, t, u, y_meas, n_poles, has_delay):
    """
    Replica exactamente la función objetivo 'error_function' usada por
    least_squares en la identificación de sistemas.
    """
    y_sim = transfer_function_response(t, u, params, n_poles, has_delay)
    return y_sim - y_meas


def format_tf_latex(params, n_poles, has_delay):
    """
    Replica exactamente la función 'format_tf_latex' de la página de
    identificación de sistemas.
    """
    K = params[0]
    tau = params[1]
    delay = params[-1] if has_delay else 0.0

    if n_poles == 2:
        zeta = params[2]
        den_str = f"{tau**2:.4f}s^2 + {2*zeta*tau:.4f}s + 1"
    else:
        den_str = f"{tau:.4f}s + 1"

    num_str = f"{K:.4f}"
    delay_str = f"e^{{-{delay:.2f}s}}" if has_delay and delay > 0.01 else ""

    return f"G(s) = \\frac{{{num_str}}}{{{den_str}}} {delay_str}"