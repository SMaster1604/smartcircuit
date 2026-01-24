import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

class Fuzzy:
    def __init__(self):
        # =============================
        # Variables lingüísticas
        # =============================
        self.error = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'error')
        self.cantidad = ctrl.Antecedent(np.arange(1, 11, 1), 'cantidad')
        self.complejidad = ctrl.Antecedent(np.arange(0, 3.01, 0.01), 'complejidad')
        self.solucion = ctrl.Consequent(np.arange(0, 10.01, 0.01), 'solucion')

        # =============================
        # Funciones de pertenencia
        # =============================
        self.error['bajo']  = fuzz.trimf(self.error.universe, [0, 0, 0.4])
        self.error['medio'] = fuzz.trimf(self.error.universe, [0.2, 0.5, 0.8])
        self.error['alto']  = fuzz.trimf(self.error.universe, [0.6, 1, 1])

        self.cantidad['baja']  = fuzz.trimf(self.cantidad.universe, [1, 1, 4])
        self.cantidad['media'] = fuzz.trimf(self.cantidad.universe, [2, 5, 8])
        self.cantidad['alta']  = fuzz.trimf(self.cantidad.universe, [6, 10, 10])

        self.complejidad['simple']   = fuzz.trimf(self.complejidad.universe, [0, 0, 1.5])
        self.complejidad['media']    = fuzz.trimf(self.complejidad.universe, [1, 2, 2.8])
        self.complejidad['compleja'] = fuzz.trapmf(self.complejidad.universe, [2.2, 2.6, 3, 3])

        self.solucion['mala']      = fuzz.trimf(self.solucion.universe, [0, 0, 4])
        self.solucion['aceptable'] = fuzz.trimf(self.solucion.universe, [3, 5, 7])
        self.solucion['optima']    = fuzz.trimf(self.solucion.universe, [6, 10, 10])

        # =============================
        # Reglas
        # =============================
        rules = [
            ctrl.Rule(self.error['bajo'] & self.cantidad['baja'], self.solucion['optima']),
            ctrl.Rule(self.error['bajo'] & self.cantidad['media'], self.solucion['optima']),
            ctrl.Rule(self.error['bajo'] & self.cantidad['alta'], self.solucion['aceptable']),

            ctrl.Rule(self.error['medio'] & self.cantidad['baja'], self.solucion['aceptable']),
            ctrl.Rule(self.error['medio'] & self.cantidad['media'], self.solucion['aceptable']),
            ctrl.Rule(self.error['medio'] & self.cantidad['alta'], self.solucion['mala']),

            ctrl.Rule(self.error['alto'], self.solucion['mala']),

            ctrl.Rule(self.complejidad['simple'] & self.error['bajo'], self.solucion['optima']),
            ctrl.Rule(self.complejidad['media'], self.solucion['aceptable']),
            ctrl.Rule(self.complejidad['compleja'], self.solucion['mala']),
        ]

        default_rule = ctrl.Rule(
            self.error['bajo'] | self.error['medio'] | self.error['alto'],
            self.solucion['aceptable']
        )

        self.system = ctrl.ControlSystem(rules + [default_rule])

    # =============================
    # API pública (una sola función)
    # =============================
    def evaluate(self, error, cantidad, complejidad):
        sim = ctrl.ControlSystemSimulation(self.system)
        sim.input['error'] = error
        sim.input['cantidad'] = cantidad
        sim.input['complejidad'] = complejidad
        sim.compute()
        return sim.output['solucion']
