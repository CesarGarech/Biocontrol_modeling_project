"""

Lógica de los modelos de biorreactor para que
sea testeable de forma independiente de los widgets del sidebar.

Las páginas de Streamlit deben importar estas funciones y llamarlas
pasando los valores de los sliders como parámetros
"""

import numpy as np
from Utils.kinetics import mu_monod, mu_sigmoidal, mu_completa, mu_fermentacion


# Modelo Batch (lote)

def modelo_lote(t, y, tipo_mu, mumax, Ks, Yxs, Ypx, Yxo, Kla, Cs, ms, Kd, mo,
                 n=2, KO=0.5, KP=0.5):
    """
    Replica exactamente la función 'modelo_lote' de modeling/lote.py
    """
    X, S, P, O2 = y

    if tipo_mu == "Simple Monod":
        mu = mu_monod(S, mumax, Ks)
    elif tipo_mu == "Sigmoidal Monod":
        mu = mu_sigmoidal(S, mumax, Ks, n=n)
    elif tipo_mu == "Monod with restrictions":
        mu = mu_completa(S, O2, P, mumax, Ks, KO=KO, KP=KP)
    else:
        mu = 0.0

    dXdt = mu * X - Kd * X
    dSdt = -1 / Yxs * mu * X - ms * X
    if S <= 0:
        dSdt = 0
    dPdt = Ypx * mu * X
    dOdt = Kla * (Cs - O2) - (1 / Yxo) * mu * X - mo * X

    return [dXdt, dSdt, dPdt, dOdt]


# Modelo Fed-batch (lote alimentado)

def calcular_flujo(t, estrategia, F_base, t_alim_inicio, t_alim_fin, F_lineal_fin=0.0):
    """
    Replica exactamente la función `calcular_flujo` de modeling/lote_alimentado.py.
    """
    if t_alim_inicio <= t <= t_alim_fin:
        if estrategia == "Constant":
            return F_base
        elif estrategia == "Exponential":
            exponent = 0.15 * (t - t_alim_inicio)
            try:
                return F_base * np.exp(exponent)
            except OverflowError:
                return float('inf')
        elif estrategia == "Step":
            t_medio = t_alim_inicio + (t_alim_fin - t_alim_inicio) / 2
            return F_base * 2 if t > t_medio else F_base
        elif estrategia == "Linear":
            delta_t = t_alim_fin - t_alim_inicio
            if delta_t > 0:
                slope = (F_lineal_fin - F_base) / delta_t
                return F_base + slope * (t - t_alim_inicio)
            else:
                return F_base
    return 0.0


def modelo_fedbatch(t, y, tipo_mu, mumax, Ks, Yxs, Ypx, Yxo, Kla, Cs, Sin, ms, Kd, mo,
                     estrategia, F_base, t_alim_inicio, t_alim_fin, F_lineal_fin=0.0,
                     n=2, KO=0.5, KP=0.5):
    """
    Replica exactamente la función `modelo_fedbatch` de modeling/lote_alimentado.py.
    """
    X, S, P, O2, V = y
    X = max(0, X)
    S = max(0, S)
    P = max(0, P)
    O2 = max(0, O2)
    V = max(1e-6, V)

    if tipo_mu == "Simple Monod":
        mu = mu_monod(S, mumax, Ks)
    elif tipo_mu == "Sigmoidal Monod":
        mu = mu_sigmoidal(S, mumax, Ks, n)
    elif tipo_mu == "Monod with restrictions":
        mu = mu_completa(S, O2, P, mumax, Ks, KO, KP)
    else:
        mu = 0

    mu = max(0, mu)

    F = calcular_flujo(t, estrategia, F_base, t_alim_inicio, t_alim_fin, F_lineal_fin)

    dXdt = (mu - Kd) * X - (F / V) * X
    dSdt = -(mu / Yxs + ms) * X + (F / V) * (Sin - S)
    dPdt = Ypx * mu * X - (F / V) * P
    consumo_o2 = (mu / Yxo + mo) * X
    dOdt = Kla * (Cs - O2) - consumo_o2 - (F / V) * O2
    dVdt = F

    return [dXdt, dSdt, dPdt, dOdt, dVdt]

# Modelo Continuo (quimiostato)
def modelo_continuo(t, y, tipo_mu,
                     mumax, Ks, Yxs, Ypx, Yxo,
                     Kla, Cs, ms, Kd, mo, Sin, D,
                     n=2.0, KO=0.5, KP=0.5):

    """
    Replica exactamente la función 'modelo_continuo' de modeling/continuo.py
    """
    X, S, P, O2 = y
 
    if tipo_mu == "Simple Monod":
        mu = mu_monod(S, mumax, Ks)
    elif tipo_mu == "Sigmoidal Monod":
        mu = mu_sigmoidal(S, mumax, Ks, n=n)
    elif tipo_mu == "Monod with restrictions":
        mu = mu_completa(S, O2, P, mumax, Ks, KO=KO, KP=KP)
    else:
        raise ValueError(f"tipo_mu desconocido: {tipo_mu!r}")
 
    dXdt = mu * X - Kd * X - D * X
    dSdt = -1 / Yxs * mu * X - ms * X + D * (Sin - S)
    dPdt = Ypx * mu * X - D * P
    dOdt = Kla * (Cs - O2) - 1 / Yxo * mu * X - mo * X - D * O2
    return [dXdt, dSdt, dPdt, dOdt]

# Modelo Fermentación alcohólica
INFINITO_PRACTICO = 1e12


def calcular_flujo_fermentacion(t, estrategia, F_base, t_alim_inicio, t_alim_fin,
                                 F_lineal_fin=None, k_exp=0.1):
    """
    Replica exactamente la función 'calcular_flujo' demodeling/fermentacion_alcoholica.py
    """
    if t_alim_inicio <= t <= t_alim_fin:
        if estrategia == "Constant":
            return F_base
        elif estrategia == "Exponential":
            try:
                return min(F_base * np.exp(k_exp * (t - t_alim_inicio)), F_base * 100)
            except OverflowError:
                return F_base * 100
        elif estrategia == "Step":
            t_medio = t_alim_inicio + (t_alim_fin - t_alim_inicio) / 2
            return F_base * 2 if t > t_medio else F_base
        elif estrategia == "Linear":
            delta_t = t_alim_fin - t_alim_inicio
            if delta_t > 1e-6:
                slope = (F_lineal_fin - F_base) / delta_t
                return max(0, F_base + slope * (t - t_alim_inicio))
            else:
                return F_base
    return 0.0


def modelo_fermentacion_odes(t, y, params):
    """
    Replica exactamente la función 'modelo_fermentacion' de modeling/fermentacion_alcoholica.py
    """
    X, S, P, O2, V = y
    X = max(1e-9, X)
    S = max(0.0, S)
    P = max(0.0, P)
    O2 = max(0.0, O2)
    V = max(1e-6, V)

    es_lote_inicial = (t < params["t_batch_inicial_fin"])

    mu = 0.0
    mu_aer = 0.0
    mu_anaer = 0.0

    if params["tipo_mu"] == "Fermentation":
        mu_aer = mu_fermentacion(
            S, P, O2, params["mumax_aerob"], params["Ks_aerob"], params["KO_aerob"],
            0, 1, INFINITO_PRACTICO, INFINITO_PRACTICO, 1, INFINITO_PRACTICO
        )
        mu_anaer = mu_fermentacion(
            S, P, O2, 0, 1, INFINITO_PRACTICO,
            params["mumax_anaerob"], params["Ks_anaerob"], params["KiS_anaerob"],
            params["KP_anaerob"], params.get("n_p", 1.0), params["KO_inhib_anaerob"]
        )
        mu = mu_aer + mu_anaer
    elif params["tipo_mu"] == "Switched Fermentation":
        if es_lote_inicial:
            current_O2 = params.get("O2_controlado", O2)
            mu_aer = mu_fermentacion(
                S, P, current_O2, params["mumax_aero"], params["Ks_aerob"], params["KO_aerob"],
                0, 1, INFINITO_PRACTICO, INFINITO_PRACTICO, 1, INFINITO_PRACTICO
            )
            mu = mu_aer
        else:
            mu_anaer = mu_fermentacion(
                S, P, O2, 0, 1, INFINITO_PRACTICO,
                params["mumax_anaero"], params["Ks_anaerob"], params["KiS_anaerob"],
                params["KP_anaerob"], params.get("n_p", 1.0), params["KO_inhib_anaerob"]
            )
            mu = mu_anaer
    elif params["tipo_mu"] == "Simple Monod":
        mu = mu_monod(S, params.get("mumax", 0.0), params["Ks"])
        mu_aer = mu
    elif params["tipo_mu"] == "Sigmoidal Monod":
        mu = mu_sigmoidal(S, params.get("mumax", 0.0), params["Ks"], params.get("n_sig", 1))
        mu_aer = mu
    elif params["tipo_mu"] == "Monod with Restrictions":
        mu = mu_completa(S, O2, P, params.get("mumax", 0.0), params["Ks"],
                          params.get("KO", 0.1), params.get("KP_gen", 50.0))
        mu_aer = mu

    mu = max(0.0, mu)
    mu_aer = max(0.0, mu_aer)
    mu_anaer = max(0.0, mu_anaer)
    mu_net = mu - params["Kd"]

    F = calcular_flujo_fermentacion(
        t, params["estrategia"], params["F_base"], params["t_alim_inicio"], params["t_alim_fin"],
        params.get("F_lineal_fin"), params.get("k_exp", 0.1)
    )

    qP = params["alpha_lp"] * mu_anaer + params["beta_lp"]
    qP = max(0.0, qP)
    rate_P = qP * X

    consumo_S_X = (mu_aer / params["Yxs"]) * X if params["Yxs"] > 1e-6 else 0
    consumo_S_P = (qP / params["Yps"]) * X if params["Yps"] > 1e-6 else 0
    consumo_S_maint = params["ms"] * X
    rate_S = consumo_S_X + consumo_S_P + consumo_S_maint

    consumo_O2_X = (mu_aer / params["Yxo"]) * X if params["Yxo"] > 1e-6 else 0
    consumo_O2_maint = params["mo"] * X
    OUR_g = consumo_O2_X + consumo_O2_maint
    OUR_mg = OUR_g * 1000.0

    dXdt = mu_net * X - (F / V) * X
    dSdt = -rate_S + (F / V) * (params["Sin"] - S)
    dPdt = rate_P - (F / V) * P
    dVdt = F

    if es_lote_inicial:
        dOdt = 0.0
    else:
        OTR = params["Kla"] * (params["Cs"] - O2)
        dOdt = OTR - OUR_mg - (F / V) * O2

    return [dXdt, dSdt, dPdt, dOdt, dVdt]

# Análisis de sensibilidad
 
def modelo_lote_sensibilidad(t, y, mumax, Ks, Yxs, Kd, Ypx, Kla, Cs, mo):
    """
    Replica exactamente la función 'modelo_lote_b' anidada dentro de analysis_page()
    """
    X, S, P, O2 = y
 
    mu = mumax * S / (Ks + S)
 
    dXdt = mu * X - Kd * X
    dSdt = (-mu / Yxs) * X - 0
    dPdt = Ypx * mu * X
    dOdt = Kla * (Cs - O2) - (mu / Yxs) * X - mo * X
 
    return [dXdt, dSdt, dPdt, dOdt]
 
 
def calcular_factores_variacion(rango_min, rango_max, n_sim):
    """
    Replica 'valores = np.linspace(1 + rango[0]/100, 1 + rango[1]/100, n_sim)' de analysis_page()
    """
    return np.linspace(1 + rango_min / 100, 1 + rango_max / 100, n_sim)
 
 
def construir_parametros_sensibilidad(parametro, factor, mumax_base, Ks_base, Yxs_base, Kd_base):
    """
    Replica el bloque if/elif de analysis_page() 
    """
    if parametro == "μ_max":
        return [mumax_base * factor, Ks_base, Yxs_base, Kd_base]
    elif parametro == "K_s":
        return [mumax_base, Ks_base * factor, Yxs_base, Kd_base]
    elif parametro == "Yxs":
        return [mumax_base, Ks_base, Yxs_base * factor, Kd_base]
    else:
        return [mumax_base, Ks_base, Yxs_base, Kd_base * factor]
 
 
def coeficiente_variacion(valores):
    """
    Replica exactamente 'df[[...]].std() / df.mean()' de analysis_page()
    (la métrica de "Sensibilidad Global"). pandas usa ddof=1 (desviación
    estándar muestral) por defecto en .std(), así que aquí se replica ese
    mismo comportamiento con numpy en vez del ddof=0 que trae por defecto.
    """
    arr = np.asarray(valores, dtype=float)
    if len(arr) < 2:
        return float('nan')
    return arr.std(ddof=1) / arr.mean()