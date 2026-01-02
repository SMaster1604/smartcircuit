# --------------------------------
# Clase Fuzzy (Lógica Borrosa para selección)
# --------------------------------
class Fuzzy:
    def __init__(self):
        # Definir los límites lingüísticos (puedes ajustarlos)
        self.error_thresholds = {"bajo": 50, "medio": 200, "alto": 1e6}  # en Ohm
        self.num_thresholds = {"bajo": 2, "medio": 4, "alto": 10}        # número de resistencias

    # --------------------------
    # Fuzzificar error
    # --------------------------
    def fuzzify_error(self, error):
        if error <= self.error_thresholds["bajo"]:
            return "bajo"
        elif error <= self.error_thresholds["medio"]:
            return "medio"
        else:
            return "alto"

    # --------------------------
    # Fuzzificar número de resistencias
    # --------------------------
    def fuzzify_num(self, num):
        if num <= self.num_thresholds["bajo"]:
            return "bajo"
        elif num <= self.num_thresholds["medio"]:
            return "medio"
        else:
            return "alto"

    # --------------------------
    # Reglas de inferencia
    # --------------------------
    def apply_rules(self, error_level, num_level):
        """
        Devuelve un puntaje difuso: cuanto más bajo, mejor
        """
        # Reglas simples:
        # - Error bajo + número bajo = óptimo (puntaje 0)
        # - Error bajo + número medio = bueno (puntaje 1)
        # - Error bajo + número alto = aceptable (puntaje 2)
        # - Error medio + número bajo = bueno (1)
        # - Error medio + número medio = aceptable (2)
        # - Error medio + número alto = malo (3)
        # - Error alto = malo (3 o 4)
        rules = {
            ("bajo", "bajo"): 0,
            ("bajo", "medio"): 1,
            ("bajo", "alto"): 2,
            ("medio", "bajo"): 1,
            ("medio", "medio"): 2,
            ("medio", "alto"): 3,
            ("alto", "bajo"): 3,
            ("alto", "medio"): 3,
            ("alto", "alto"): 4
        }
        return rules.get((error_level, num_level), 4)

    # --------------------------
    # Evaluar varias soluciones
    # --------------------------
    def evaluate_solutions(self, solutions, errors):
        """
        solutions: lista de listas de tuplas [(valor, 'S/P'), ...]
        errors: lista de errores asociados
        Devuelve la mejor solución según la lógica difusa
        """
        best_score = float('inf')
        best_solution = None

        for sol, err in zip(solutions, errors):
            num_resistors = len(sol)
            error_level = self.fuzzify_error(err)
            num_level = self.fuzzify_num(num_resistors)
            score = self.apply_rules(error_level, num_level)
            # Penalizamos si hay empate dando preferencia a menor error
            if score < best_score or (score==best_score and err<min(errors)):
                best_score = score
                best_solution = sol

        return best_solution, best_score
