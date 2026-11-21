"""
Utils/advanced_control.py

Lógica algorítmica pura extraída de las páginas de control avanzado
"""

import numpy as np


# Colocación ortogonal (EKF-NMPC / NMPC): matrices C, D de Lagrange

def collocation_matrices(m, scheme='legendre'):
    """
    Replica exactamente la construcción de self.tau_root, self.C, self.D
    dentro de NMPCBioreactor.__init__() (idéntica en ekf_nmpc_page.py y
    en nmpc_page.py).
    """
    import casadi as ca

    tau_root = np.append(0, ca.collocation_points(m, scheme))
    C = np.zeros((m + 1, m + 1))
    D = np.zeros(m + 1)
    EPSILON = 1e-10
    for j in range(m + 1):
        p = np.poly1d([1])
        for r in range(m + 1):
            if r != j:
                p *= np.poly1d([1, -tau_root[r]]) / (tau_root[j] - tau_root[r] + EPSILON)
        p_der = np.polyder(p)
        for i in range(m + 1):
            C[j, i] = np.polyval(p_der, tau_root[i])
        p_int = np.polyint(p)
        D[j] = np.polyval(p_int, 1.0)
    return tau_root, C, D


# Coeficientes de colocación Radau IIA fijos (rto_page, d=2)

def radau_coefficients(d):
    """
    Replica exactamente la función 'radau_coefficients' de rto_page.py.
    Sólo implementada para d=2 (igual que el original).
    """
    if d == 2:
        C_mat = np.array([
            [-2.0, 2.0],
            [1.5, -4.5],
            [0.5, 2.5]
        ])
        D_vec = np.array([0.0, 0.0, 1.0])
        return C_mat, D_vec
    else:
        raise NotImplementedError("Only implemented for d=2.")


# Filtro de Kalman extendido (EKF): pasos algebraicos de predicción/actualización

def ekf_predict_covariance(P_est, Fk, Q):
    """
    Replica exactamente el paso de predicción de covarianza del EKF.
    """
    return Fk @ P_est @ Fk.T + Q


def ekf_update(x_pred, P_pred, z_meas, h_pred, Hk, R):
    """
    Replica exactamente el paso de actualización (corrección) del EKF
    """
    n = P_pred.shape[0]
    Sk = Hk @ P_pred @ Hk.T + R
    Kk = P_pred @ Hk.T @ np.linalg.pinv(Sk)
    innovation = z_meas - h_pred
    x_upd = x_pred + Kk @ innovation
    P_upd = (np.eye(n) - Kk @ Hk) @ P_pred
    return x_upd, P_upd, Kk


# LMPC: matrices de predicción (estado futuro como función de x0 y U)

def lmpc_prediction_matrices(Ad, Bd, Cd, N, M):
    """
    Replica exactamente la construcción de self.F y self.Phi dentro de
    LMPCController._build_qp_matrices().

    Returns
    -------
    F : np.ndarray, shape (ny*(N+1), nx)
    Phi : np.ndarray, shape (ny*(N+1), nu*M)
    """
    nx = Ad.shape[0]
    nu = Bd.shape[1]
    ny = Cd.shape[0]

    Sx = np.zeros((nx * (N + 1), nx))
    Su = np.zeros((nx * (N + 1), nu * M))
    Sx[0:nx, :] = np.eye(nx)

    for k in range(N):
        Sx[(k + 1) * nx:(k + 2) * nx, :] = Ad @ Sx[k * nx:(k + 1) * nx, :]
        for j in range(min(k + 1, M)):
            if j == 0:
                Su[(k + 1) * nx:(k + 2) * nx, j * nu:(j + 1) * nu] = Bd
            else:
                Su[(k + 1) * nx:(k + 2) * nx, j * nu:(j + 1) * nu] = \
                    Ad @ Su[k * nx:(k + 1) * nx, (j - 1) * nu:j * nu]
        for j in range(min(k + 1, M), k + 1):
            Su[(k + 1) * nx:(k + 2) * nx, (M - 1) * nu:M * nu] += \
                np.linalg.matrix_power(Ad, k + 1 - j) @ Bd

    Cy_ext = np.zeros((ny * (N + 1), nx * (N + 1)))
    for k in range(N + 1):
        Cy_ext[k * ny:(k + 1) * ny, k * nx:(k + 1) * nx] = Cd

    F = Cy_ext @ Sx
    Phi = Cy_ext @ Su
    return F, Phi


# Control difuso: saneamiento de puntos de funciones de membresía

def safe_trimf_points(a, b, c, max_val=None):
    """
    Replica exactamente la función 'safe_trimf_points' de fuzzy_control_page.py.
    """
    if max_val is not None:
        points = sorted([min(a, max_val), min(b, max_val), min(c, max_val)])
        return points
    else:
        a, b, c = sorted([a, b, c])
        if a == c:
            c = a + 0.01
        return (a, b, c)


# Control difuso: lógica de reglas (modulación por influencia del sustrato)

def ph_output_modifier(substrate_level, error_level, sub_inf):
    """
    Replica exactamente la función 'get_output_modifier' anidada dentro
    de create_ph_fuzzy_controller().
    """
    action_reduction = {
        'strong_acid': 'mild_acid',
        'strong_base': 'mild_base',
        'mild_acid': 'neutral',
        'mild_base': 'neutral',
        'neutral': 'neutral',
    }
    if sub_inf < 0.3:
        return error_level
    elif sub_inf < 0.7:
        if substrate_level in ['high', 'very_high'] and error_level in ['strong_acid', 'strong_base']:
            return action_reduction.get(error_level, error_level)
        return error_level
    else:
        if substrate_level == 'very_high':
            return 'neutral'
        elif substrate_level == 'high' and error_level in ['strong_acid', 'strong_base']:
            return 'neutral'
        elif substrate_level == 'high' and error_level in ['mild_acid', 'mild_base']:
            return 'neutral'
        return error_level


def temp_output_modifier(substrate_level, error_level, sub_inf):
    """
    Replica exactamente la función 'get_output_modifier' anidada dentro
    de create_temperature_fuzzy_controller().
    """
    if sub_inf < 0.3:
        return error_level
    elif sub_inf < 0.7:
        if substrate_level in ['high', 'very_high']:
            if error_level in ['strong_heating', 'mild_heating']:
                return 'mild_heating' if error_level == 'strong_heating' else 'neutral'
            elif error_level == 'mild_cooling':
                return 'strong_cooling'
        return error_level
    else:
        if substrate_level == 'very_high':
            if 'heating' in error_level:
                return 'neutral'
            elif error_level == 'neutral':
                return 'mild_cooling'
            else:
                return 'strong_cooling'
        elif substrate_level == 'high':
            if error_level == 'strong_heating':
                return 'neutral'
            elif error_level == 'mild_heating':
                return 'neutral'
            elif error_level == 'mild_cooling':
                return 'strong_cooling'
        return error_level


def substrate_adjusted_feed(error_cat, level_cat):
    """
    Replica exactamente la función 'get_adjusted_feed' anidada dentro de
    create_substrate_fuzzy_controller().
    """
    error_to_base_feed = {
        'very_negative': 'none',
        'negative': 'none',
        'zero': 'very_low',
        'positive': 'medium',
        'very_positive': 'high',
    }
    level_categories = ['very_low', 'low', 'medium', 'high', 'very_high']
    feed_levels = ['none', 'very_low', 'low', 'medium', 'high', 'very_high']

    base_feed = error_to_base_feed[error_cat]
    if base_feed == 'none':
        return 'none'

    base_idx = feed_levels.index(base_feed)
    level_idx = level_categories.index(level_cat)

    if level_idx >= 4:
        return 'none'
    elif level_idx >= 3:
        adjusted_idx = max(0, base_idx - 2)
    elif level_idx >= 2:
        adjusted_idx = max(0, base_idx - 1)
    else:
        if 'positive' in error_cat:
            adjusted_idx = min(len(feed_levels) - 1, base_idx + 1)
        else:
            adjusted_idx = base_idx

    return feed_levels[adjusted_idx]