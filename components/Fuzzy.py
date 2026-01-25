import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# ============================================================
# 1. VARIABLES LINGÜÍSTICAS
# ============================================================

error = ctrl.Antecedent(np.arange(0, 0.51, 0.01), 'error')
cantidad = ctrl.Antecedent(np.arange(1, 11, 1), 'cantidad')
complejidad = ctrl.Antecedent(np.arange(0, 3.01, 0.01), 'complejidad')
solucion = ctrl.Consequent(np.arange(0, 10.01, 0.01), 'solucion')

# ============================================================
# 2. FUNCIONES DE PERTENENCIA
# ============================================================

# ERROR
error['bajo'] = fuzz.trapmf(error.universe, [0.0, 0.0, 0.01, 0.03])
error['medio'] = fuzz.trimf(error.universe, [0.02, 0.06, 0.15])
error['alto'] = fuzz.trapmf(error.universe, [0.10, 0.20, 0.50, 0.50])

# CANTIDAD
cantidad['baja'] = fuzz.trapmf(cantidad.universe, [1, 1, 3, 4.5])
cantidad['media'] = fuzz.trimf(cantidad.universe, [3.5, 6, 8])
cantidad['alta'] = fuzz.trapmf(cantidad.universe, [6, 8, 10, 10])

# COMPLEJIDAD
complejidad['simple'] = fuzz.trapmf(complejidad.universe, [0.0, 0.0, 1.2, 1.8])
complejidad['media'] = fuzz.trimf(complejidad.universe, [1.5, 2.0, 2.5])
complejidad['compleja'] = fuzz.trapmf(complejidad.universe, [2.2, 2.8, 3.0, 3.0])

# SALIDA
solucion['mala'] = fuzz.trapmf(solucion.universe, [0, 0, 3, 5])
solucion['aceptable'] = fuzz.trimf(solucion.universe, [4, 6, 8])
solucion['optima'] = fuzz.trapmf(solucion.universe, [7, 8.5, 10, 10])

# ============================================================
# 3. REGLAS DIFUSAS
# ============================================================

reglas = [
    ctrl.Rule(error['bajo'] & cantidad['baja'], solucion['optima']),
    ctrl.Rule(error['bajo'] & complejidad['simple'], solucion['optima']),

    ctrl.Rule(error['bajo'] & cantidad['alta'], solucion['aceptable']),
    ctrl.Rule(error['medio'] & cantidad['baja'], solucion['aceptable']),

    ctrl.Rule(error['alto'], solucion['mala']),
    ctrl.Rule(error['medio'] & complejidad['compleja'], solucion['mala']),
    ctrl.Rule(error['medio'] & cantidad['alta'], solucion['mala']),
]

sistema_fuzzy = ctrl.ControlSystem(reglas)


# ============================================================
# 4. FUNCIÓN DE EVALUACIÓN
# ============================================================

def evaluar_solucion(error_val, cantidad_val, complejidad_val):
    e_val = min(0.5, max(0.0, error_val))
    c_val = min(10, max(1, cantidad_val))
    k_val = min(3.0, max(0.0, complejidad_val))

    sim = ctrl.ControlSystemSimulation(sistema_fuzzy)

    sim.input['error'] = e_val
    sim.input['cantidad'] = c_val
    sim.input['complejidad'] = k_val

    try:
        sim.compute()
        return sim.output.get('solucion', 0.0)
    except:
        return 0.0


# ============================================================
# 5. CLASIFICACIÓN LINGÜÍSTICA
# ============================================================

def clasificar_solucion(valor):
    m_mala = fuzz.interp_membership(solucion.universe, solucion['mala'].mf, valor)
    m_aceptable = fuzz.interp_membership(solucion.universe, solucion['aceptable'].mf, valor)
    m_optima = fuzz.interp_membership(solucion.universe, solucion['optima'].mf, valor)

    memberships = {
        "mala": m_mala,
        "aceptable": m_aceptable,
        "optima": m_optima
    }

    return max(memberships, key=memberships.get)
