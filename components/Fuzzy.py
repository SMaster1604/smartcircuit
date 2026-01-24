import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# ============================================================
# 1. VARIABLES LINGÜÍSTICAS
# ============================================================

error = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'error')
cantidad = ctrl.Antecedent(np.arange(1, 11, 1), 'cantidad')
complejidad = ctrl.Antecedent(np.arange(0, 3.01, 0.01), 'complejidad')
solucion = ctrl.Consequent(np.arange(0, 10.01, 0.01), 'solucion')

# ============================================================
# 2. FUNCIONES DE PERTENENCIA (SIN HUECOS)
# ============================================================

# ERROR
error['bajo']  = fuzz.trimf(error.universe, [0.0, 0.0, 0.4])
error['medio'] = fuzz.trimf(error.universe, [0.2, 0.5, 0.8])
error['alto']  = fuzz.trimf(error.universe, [0.6, 1.0, 1.0])

# CANTIDAD
cantidad['baja']  = fuzz.trimf(cantidad.universe, [1, 1, 4])
cantidad['media'] = fuzz.trimf(cantidad.universe, [2, 5, 8])
cantidad['alta']  = fuzz.trimf(cantidad.universe, [6, 10, 10])

# COMPLEJIDAD
complejidad['simple']   = fuzz.trimf(complejidad.universe, [0.0, 0.0, 1.5])
complejidad['media']    = fuzz.trimf(complejidad.universe, [1.0, 2.0, 2.8])
complejidad['compleja'] = fuzz.trapmf(complejidad.universe, [2.2, 2.6, 3.0, 3.0])

# SALIDA
solucion['mala']       = fuzz.trimf(solucion.universe, [0, 0, 4])
solucion['aceptable']  = fuzz.trimf(solucion.universe, [3, 5, 7])
solucion['optima']     = fuzz.trimf(solucion.universe, [6, 10, 10])

# ============================================================
# 3. REGLAS DIFUSAS (COBERTURA TOTAL)
# ============================================================

reglas = [
    ctrl.Rule(error['bajo'] & cantidad['baja'], solucion['optima']),
    ctrl.Rule(error['bajo'] & cantidad['media'], solucion['optima']),
    ctrl.Rule(error['bajo'] & cantidad['alta'], solucion['aceptable']),

    ctrl.Rule(error['medio'] & cantidad['baja'], solucion['aceptable']),
    ctrl.Rule(error['medio'] & cantidad['media'], solucion['aceptable']),
    ctrl.Rule(error['medio'] & cantidad['alta'], solucion['mala']),

    ctrl.Rule(error['alto'], solucion['mala']),

    ctrl.Rule(complejidad['simple'] & error['bajo'], solucion['optima']),
    ctrl.Rule(complejidad['media'], solucion['aceptable']),
    ctrl.Rule(complejidad['compleja'], solucion['mala']),
]

# Regla de respaldo (NUNCA falla)
regla_default = ctrl.Rule(
    error['bajo'] | error['medio'] | error['alto'],
    solucion['aceptable']
)

sistema_fuzzy = ctrl.ControlSystem(reglas + [regla_default])

# ============================================================
# 4. FUNCIÓN DE EVALUACIÓN (SEGURA)
# ============================================================

def evaluar_solucion(error_val, cantidad_val, complejidad_val):
    sim = ctrl.ControlSystemSimulation(sistema_fuzzy)

    sim.input['error'] = error_val
    sim.input['cantidad'] = cantidad_val
    sim.input['complejidad'] = complejidad_val

    sim.compute()

    return sim.output.get('solucion', 0.0)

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

# ============================================================
# 6. EJEMPLO
# ============================================================

if __name__ == "__main__":
    score = evaluar_solucion(
        error_val=0.70,
        cantidad_val=3,
        complejidad_val=2.4
    )

    etiqueta = clasificar_solucion(score)

    print("Puntuación difusa:", round(score, 2))
    print("Clasificación lingüística:", etiqueta)
