"""
Utils/param_estimation.py
"""

import numpy as np

from Utils.advanced_control import ekf_predict_covariance, ekf_update


# Modelo de planta compartido (EKF y generación de datos para la ANN)

def modelo_estado_bioproceso(x, dt, Ks=0.1, alpha=0.1):

    X, S, P, mu_max, Yxs = x
    mu = mu_max * (S / (Ks + S))
    dX = mu * X
    dS = -(1.0 / Yxs) * dX
    dP = alpha * dX
    return np.array([
        X + dt * dX,
        S + dt * dS,
        P + dt * dP,
        mu_max,
        Yxs,
    ])


def modelo_medicion_bioproceso(x, OD_sat=8.0, k_OUR=0.5, pH0=7.0, k_acid=0.2,
                                P0_meas_ref=0.0, Tset=30.0, k_Temp=0.02):
    """
    Replica exactamente el modelo de medición usado en ekf_page()
    """
    X, S, P = x[0], x[1], x[2]
    OD = OD_sat - k_OUR * X
    pH = pH0 - k_acid * (P - P0_meas_ref)
    T = Tset + k_Temp * (X * S)
    return np.array([OD, pH, T])


# Jacobiano numérico (diferencias finitas centradas)

def jacobiano_numerico(func, x, eps=1e-6, **kwargs):
    """
    Calcula el Jacobiano de `func` en `x` por diferencias finitas
    centradas.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    f0 = np.asarray(func(x, **kwargs), dtype=float)
    m = len(f0)
    J = np.zeros((m, n))
    for i in range(n):
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus[i] += eps
        x_minus[i] -= eps
        f_plus = np.asarray(func(x_plus, **kwargs), dtype=float)
        f_minus = np.asarray(func(x_minus, **kwargs), dtype=float)
        J[:, i] = (f_plus - f_minus) / (2 * eps)
    return J


# Un paso completo de predicción + corrección del EKF, usando el modelo
# de planta de arriba y los pasos algebraicos ya probados en
# Utils/advanced_control.py

def paso_ekf_bioproceso(x_est, P_est, z_meas, dt, Q, R, Ks=0.1, alpha=0.1,
                         meas_kwargs=None):
    meas_kwargs = meas_kwargs or {}

    x_pred = modelo_estado_bioproceso(x_est, dt, Ks=Ks, alpha=alpha)
    Fk = jacobiano_numerico(modelo_estado_bioproceso, x_est, dt=dt, Ks=Ks, alpha=alpha)
    P_pred = ekf_predict_covariance(P_est, Fk, Q)

    Hk = jacobiano_numerico(modelo_medicion_bioproceso, x_pred, **meas_kwargs)
    h_pred = modelo_medicion_bioproceso(x_pred, **meas_kwargs)

    x_upd, P_upd, _ = ekf_update(x_pred, P_pred, z_meas, h_pred, Hk, R)
    return x_upd, P_upd