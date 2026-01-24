import os
from models import Resistor
from components.Vision import VisionSystem
from components.Inventory import Inventory


# NOTA: Descomenta estas líneas cuando tengas los archivos creados
# from modules.genetic_solver import GeneticSolver
# from modules.fuzzy_evaluator import FuzzyEvaluator

class SystemController:
    def __init__(self):
        print("Iniciando módulos del sistema...")

        # 1. Módulo de Inventario (Memoria)
        self.inventory = Inventory()

        # 2. Módulo de Visión
        self.vision = VisionSystem()

        # 3. Módulos de IA (Placeholder hasta que los implementes)
        # self.genetic = GeneticSolver()
        # self.fuzzy = FuzzyEvaluator()

    # =======================================================
    # FLUJO 1: VISIÓN -> VALIDACIÓN -> INVENTARIO
    # =======================================================
    def flow_add_resistor(self):
        print("\n--- MODO ESCÁNER DE VISIÓN ---")

        # 1. Pedir ruta (se puede mejorar con un selector de archivos gráfico luego)
        path = input("Introduce la ruta de la imagen (ej: 'fotos/r1.jpg'): ").strip()

        # Quitamos comillas si el usuario copió la ruta como "path"
        path = path.replace('"', '').replace("'", "")

        if not os.path.exists(path):
            print(f"[!] Error: El archivo '{path}' no existe.")
            return

        try:
            print("... Procesando imagen (esto puede tardar unos segundos) ...")

            # Llamada al sistema de visión (con debug=True para ver tus gráficas)
            resistor_obj = self.vision.process_image(path, debug_mode=True)

            # Mostramos resultado preliminar
            print("\n" + "-" * 30)
            print(f"DETECTADO: {resistor_obj.value} Ohms")
            print(f"Tolerancia: ±{resistor_obj.tolerance}%")
            print(f"Colores leídos: {resistor_obj.colors}")
            print("-" * 30)

            # Menú de validación humana
            self._handle_validation_menu(resistor_obj)

        except Exception as e:
            print(f"\n[!] Error en Visión: {e}")

    def _handle_validation_menu(self, resistor_obj: Resistor):
        while True:
            print("\n¿Qué deseas hacer?")
            print("1. ACEPTAR y Guardar")
            print("2. CORREGIR valor manualmente")
            print("3. RECHAZAR (Cancelar)")

            choice = input(">> ").strip()

            if choice == "1":
                # Guardamos en inventario
                new_id = self.inventory.add_component(
                    value=resistor_obj.value,
                    tolerance=resistor_obj.tolerance,
                    colors=resistor_obj.colors
                )
                print(f"\n[OK] Resistencia guardada correctamente con ID: {new_id}")
                break

            elif choice == "2":
                try:
                    new_val = float(input("Introduce el valor real en Ohms: "))
                    resistor_obj.value = new_val
                    print(f"[INFO] Valor actualizado a {new_val} Ohms. (Recuerda elegir opción 1 para guardar)")
                except ValueError:
                    print("[!] Por favor, introduce un número válido.")

            elif choice == "3":
                print("[INFO] Operación cancelada. No se guardó nada.")
                break
            else:
                print("Opción no válida.")

    # =======================================================
    # FLUJO 2: CALCULAR OBJETIVO (GENÉTICO + FUZZY)
    # =======================================================
    def flow_calculate_target(self):
        print("\n--- MODO SOLUCIONADOR DE CIRCUITOS (IA) ---")

        # Verificar si hay stock suficiente para hacer algo
        if self.inventory.get_total_count() < 1:
            print("[!] El inventario está vacío. Escanea resistencias primero.")
            return

        try:
            target_ohms = float(input("¿Qué resistencia objetivo (Ohms) necesitas?: "))
        except ValueError:
            print("[!] Debes introducir un número.")
            return

        print(f"\nBuscando combinaciones para {target_ohms} Ω usando el stock actual...")

        # OBTENER DATOS PARA EL GENÉTICO
        # stock_disponible = self.inventory.get_all()

        # --- AQUÍ IRÁ TU LÓGICA DE IA CUANDO TENGAS LOS ARCHIVOS ---
        # 1. Genético busca soluciones matemáticas
        # solutions = self.genetic.find_best_combinations(target_ohms, stock_disponible)

        # 2. Fuzzy evalúa cuál es la mejor "físicamente"
        # best_choice = self.fuzzy.evaluate_solutions(solutions)

        # print(f"Mejor solución encontrada: {best_choice}")

        print("\n[TODO] Este módulo está pendiente de conectar con 'genetic_solver.py'")
        print(f"Simulación: Se buscaría {target_ohms} Ohms entre {self.inventory.get_total_count()} componentes.")

    # =======================================================
    # UTILIDADES
    # =======================================================
    def flow_show_inventory(self):
        print("\n--- INVENTARIO ACTUAL ---")
        items = self.inventory.get_all()

        if not items:
            print("(Vacío)")
        else:
            print(f"Total ítems: {len(items)}")
            print("ID\t| Valor (Ω)\t| Tolerancia\t| Colores")
            print("-" * 60)
            for item in items:
                # Formato agradable
                colores_str = ", ".join(item.colors) if item.colors else "N/A"
                print(f"{item.id}\t| {item.value}\t\t| {item.tolerance}%\t\t| [{colores_str}]")
            print("-" * 60)