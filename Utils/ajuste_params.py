"""
Utils/ajuste_parametros.py

Lógica pura (sin Streamlit) de las páginas de estimación de parámetros
"""

import numpy as np
from Utils.kinetics import mu_monod, mu_sigmoidal, mu_completa, mu_fermentacion
 
 
# Cálculo de flujo de alimentación (fed-batch, con inhibición por sustrato)
 
def calculate_feed_rate(t, strategy, t_start, t_end, F_min, F_max, V0=None, mu_set=None,
                         Xs_f_ratio=None, Sf=None, step_data=None, X_current=None, V_current=None):
    """
    Replica exactamente la función 'calculate_feed_rate' usada por
    ajuste_parametros_fedbatch_page().
    """
    t = float(t)
    t_start = float(t_start)
    t_end = float(t_end)
 
    if t < t_start - 1e-9 or t > t_end + 1e-9:
        return 0.0
 
    F_min = float(F_min)
    F_max = float(F_max)
 
    if strategy == 'Constant':
        return F_max
 
    elif strategy == 'Linear':
        if abs(t_end - t_start) < 1e-9:
            return F_max if abs(t - t_start) < 1e-9 else 0.0
        F = F_min + (F_max - F_min) * (t - t_start) / (t_end - t_start)
        return max(F_min, min(F, F_max))
 
    elif strategy == 'Exponential (Simple)':
        if abs(t_end - t_start) < 1e-9 or F_min <= 1e-9 or F_max < F_min:
            if abs(t_end - t_start) < 1e-9:
                return F_max if abs(t - t_start) < 1e-9 else 0.0
            else:
                return F_min if F_min > 1e-9 else 0.0
        k = np.log(F_max / F_min) / (t_end - t_start)
        F = F_min * np.exp(k * (t - t_start))
        return max(F_min, min(F, F_max))
 
    elif strategy == 'Exponential (constant mu)':
        if mu_set is None or X_current is None or V_current is None or Sf is None or Xs_f_ratio is None or Sf <= 1e-9 or Xs_f_ratio <= 1e-9 or mu_set < 0:
            return 0.0
        Yxs_est = float(Xs_f_ratio)
        if Yxs_est <= 1e-9 or Sf <= 1e-9 or X_current < 0 or V_current < 0:
            return 0.0
        F = (mu_set / Yxs_est) * X_current * V_current / Sf
        return max(F_min, min(F, F_max))
 
    elif strategy == 'Step':
        if not step_data:
            return 0.0
        step_data.sort(key=lambda item: item[0])
        current_flow = 0.0
        last_step_time = t_start
        flow_in_interval = 0.0
        found_interval = False
        for i, (step_time, flow_value) in enumerate(step_data):
            step_time = float(step_time)
            flow_value = float(flow_value)
            if t >= last_step_time - 1e-9 and t < step_time - 1e-9:
                current_flow = flow_in_interval
                found_interval = True
                break
            if step_time >= t_start - 1e-9:
                flow_in_interval = flow_value
            last_step_time = step_time
        if not found_interval and t >= last_step_time - 1e-9:
            current_flow = flow_in_interval
        if t < t_start - 1e-9 or t > t_end + 1e-9:
            return 0.0
        else:
            return max(F_min, min(current_flow, F_max))
    else:
        return 0.0
 
 
# Modelo ODE para ajuste en lote (ajuste_parametros_page)
 
def modelo_ode_batch_ajuste(t, y, params):
    """
    Replica exactamente la función 'modelo_ode' anidada dentro de
    ajuste_parametros_page(). Siempre usa Monod simple; dO2dt está
    simplificado a 0 (tal como en el original).
 
    params : [mumax, Ks, Yxs, Kd, Ypx]
    """
    X, S, P, O2 = y
    mumax, Ks, Yxs, Kd, Ypx = params
 
    mu = mumax * S / (Ks + S)
 
    dXdt = mu * X - Kd * X
    dSdt = -(mu / Yxs) * X
    dPdt = Ypx * mu * X
    dO2dt = 0
 
    return [dXdt, dSdt, dPdt, dO2dt]
 
 
# Modelo ODE para ajuste fed-batch con inhibición por sustrato
 
def modelo_ode_fedbatch_ajuste(t, y, params, feed_params):
    """
    Replica exactamente la función 'modelo_ode_fedbatch' de
    ajuste_parametros_fedbatch_page(), incluyendo inhibición por sustrato
    (Haldane) vía el parámetro Ksi.
 
    params : [mumax, Ks, Yxs, Kd, Ypx, Ksi]  (6 elementos, obligatorio)
    """
    X, S, P, O2, V = y
    if len(params) != 6:
        raise ValueError(f"6 parameters were expected [mumax, Ks, Yxs, Kd, Ypx, Ksi], but only {len(params)} were received")
    mumax, Ks, Yxs, Kd, Ypx, Ksi = params
 
    strategy = feed_params['strategy']
    t_start = feed_params['t_start']
    t_end = feed_params['t_end']
    F_min = feed_params['F_min']
    F_max = feed_params['F_max']
    Sf = feed_params['Sf']
    Xf = feed_params['Xf']
    Pf = feed_params['Pf']
    step_data = feed_params.get('step_data', None)
    mu_set = feed_params.get('mu_set', None)
    V0 = feed_params.get('V0', None)
    Yxs_param_for_F = max(Yxs, 1e-9)
 
    F = calculate_feed_rate(t, strategy, t_start, t_end, F_min, F_max,
                             V0=V0, mu_set=mu_set, Xs_f_ratio=Yxs_param_for_F, Sf=Sf,
                             step_data=step_data, X_current=X, V_current=V)
 
    X_safe = max(X, 0.0)
    S_safe = max(S, 0.0)
    V_safe = max(V, 1e-9)
    D = F / V_safe
 
    Ks_safe = max(Ks, 1e-9)
    Yxs_safe = max(Yxs, 1e-9)
    Kd_safe = max(Kd, 0.0)
    Ypx_safe = max(Ypx, 0.0)
    mumax_safe = max(mumax, 0.0)
    Ksi_safe = max(Ksi, 1e-6)
 
    denominator = Ks_safe + S_safe + (S_safe ** 2 / Ksi_safe)
    if denominator <= 1e-12:
        mu = 0.0
    else:
        mu = mumax_safe * S_safe / denominator
    mu = max(mu, 0.0)
 
    dXdt = mu * X_safe - Kd_safe * X_safe - D * X + D * Xf
    dSdt = -(mu / Yxs_safe) * X_safe + D * (Sf - S)
    dPdt = Ypx_safe * mu * X_safe - D * P + D * Pf
    dO2dt = 0
    dVdt = F
 
    return [dXdt, dSdt, dPdt, dO2dt, dVdt]
 
 
# Modelo ODE para ajuste de fermentación alcohólica
 
def modelo_fermentacion_ajuste(t, y, params):
    """
    Replica exactamente la función 'modelo_fermentacion' de
    ajuste_parametros_ferm_page() (Kla fijo, sin fase conmutada).
    """
    X, S, P, O2, V = y
    X = max(1e-9, X)
    S = max(0, S)
    P = max(0, P)
    O2 = max(0, O2)
    V = max(1e-6, V)
 
    tipo_mu = params.get("tipo_mu", "Simple Monod")
    Ks = params.get("Ks", 1.0)
    Yxs = params.get("Yxs", 0.1)
    Yps = params.get("Yps", 0.45)
    Yxo = params.get("Yxo", 0.8)
    alpha_lp = params.get("alpha_lp", 2.2)
    beta_lp = params.get("beta_lp", 0.05)
    ms = params.get("ms", 0.02)
    mo = params.get("mo", 0.01)
    Kd = params.get("Kd", 0.01)
    Kla = params.get("Kla", 100.0)
    Cs = params.get("Cs", 7.5)
    Sin = params.get("Sin", 400.0)
    t_batch_inicial_fin = params.get("t_batch_inicial_fin", 10.0)
    t_alim_inicio = params.get("t_alim_inicio", 10.1)
    t_alim_fin = params.get("t_alim_fin", 34.1)
    estrategia = params.get("estrategia", "Constant")
    F_base = params.get("F_base", 0.1)
    F_lineal_fin_val = params.get("F_lineal_fin", F_base * 2)
    k_exp_val = params.get("k_exp", 0.1)
 
    F = 0.0
    if t_alim_inicio <= t <= t_alim_fin:
        if estrategia == "Constant":
            F = F_base
        elif estrategia == "Exponential":
            try:
                F = min(F_base * np.exp(k_exp_val * (t - t_alim_inicio)), F_base * 100)
            except OverflowError:
                F = F_base * 100
        elif estrategia == "Step":
            t_medio = t_alim_inicio + (t_alim_fin - t_alim_inicio) / 2
            F = F_base * 2 if t > t_medio else F_base
        elif estrategia == "Linear":
            delta_t = t_alim_fin - t_alim_inicio
            if delta_t > 1e-6:
                slope = (F_lineal_fin_val - F_base) / delta_t
                F = max(0, F_base + slope * (t - t_alim_inicio))
            else:
                F = F_base
    F = max(0, F)
    es_lote_inicial = (t < t_batch_inicial_fin)
 
    mu = 0.0
    if tipo_mu == "Fermentaction":
        mu = mu_fermentacion(S, P, O2, params["mumax_aerob"], params["Ks_aerob"], params["KO_aerob"],
                              params["mumax_anaerob"], params["Ks_anaerob"], params["KiS_anaerob"],
                              params["KP_anaerob"], params["n_p"], params["KO_inhib_anaerob"])
    elif tipo_mu == "Simple Monod":
        mu = mu_monod(S, params["mumax"], Ks)
    elif tipo_mu == "Sigmoidal Monod":
        mu = mu_sigmoidal(S, params["mumax"], Ks, params["n_sig"])
    elif tipo_mu == "Monod with restrictions":
        mu = mu_completa(S, O2, P, params["mumax"], Ks, params["KO"], params["KP_gen"])
    else:
        mu = mu_monod(S, params.get("mumax", 0.0), Ks)
    mu = max(0, mu)
 
    Yxs = max(1e-6, Yxs)
    Yps = max(1e-6, Yps)
    Yxo = max(1e-6, Yxo)
    qP = alpha_lp * mu + beta_lp
    rate_P = qP * X
    consumo_S_X = (mu / Yxs) * X
    consumo_S_P_correcto = rate_P / Yps
    consumo_S_maint = ms * X
    rate_S = consumo_S_X + consumo_S_P_correcto + consumo_S_maint
    consumo_O2_X = (mu / Yxo) * X
    consumo_O2_maint = mo * X
    OUR_g = consumo_O2_X + consumo_O2_maint
    OUR_mg = OUR_g * 1000.0
 
    dXdt = (mu - Kd) * X - (F / V) * X
    dSdt = -rate_S + (F / V) * (Sin - S)
    dPdt = rate_P - (F / V) * P
    dVdt = F
    if es_lote_inicial:
        dOdt = 0.0
    else:
        dOdt = Kla * (Cs - O2) - OUR_mg - (F / V) * O2
    return [dXdt, dSdt, dPdt, dOdt, dVdt]