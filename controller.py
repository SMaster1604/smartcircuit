import os
import sys
# Imports corregidos según tu estructura de carpetas
from components.Resistor import Resistor
from components.Vision import VisionSystem
from components.Inventory import Inventory
from components.Genetic import GeneticOptimizer
from components.Fuzzy import evaluar_solucion, clasificar_solucion


# --- CLASE DE ESTILOS Y COLORES ---
class C:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    GREY = "\033[90m"


class SystemController:
    def __init__(self):
        print(f"{C.GREY}Iniciando módulos del sistema...{C.RESET}")

        # 1. Base de datos en memoria
        self.inventory = Inventory()

        # 2. Sistema de visión artificial
        self.vision = VisionSystem()

        # Carga automática de resistencias para pruebas (Genético)
        self._cargar_banco_pruebas()

    def _cargar_banco_pruebas(self):
        """Genera un inventario ficticio con resistencias comunes."""
        print(f"{C.BLUE}>> [DEBUG] Generando banco de resistencias de prueba...{C.RESET}")

        lotes = [
            (100, 6), (220, 4), (330, 4),
            (1000, 5), (4700, 3), (10000, 3), (10, 2)
        ]

        for valor, cantidad in lotes:
            for _ in range(cantidad):
                self.inventory.add_component(
                    value=valor,
                    tolerance=5.0,
                    colors=["Simulado", "Test"]
                )

        total = self.inventory.get_total_count()
        print(
            f"{C.BLUE}>> [DEBUG] ¡Carga completa! Tienes {C.BOLD}{total}{C.RESET}{C.BLUE} resistencias listas.{C.RESET}\n")

    # =======================================================
    # FLUJO 1: VISIÓN -> VALIDACIÓN -> INVENTARIO
    # =======================================================
    def flow_add_resistor(self):
        print(f"\n{C.CYAN}{C.BOLD}--- MODO ESCÁNER DE VISIÓN ---{C.RESET}")

        path = input(f"{C.YELLOW}Introduce la ruta de la imagen (ej: 'fotos/r1.jpg'): {C.RESET}").strip()
        path = path.replace('"', '').replace("'", "")

        if not os.path.exists(path):
            print(f"{C.RED}[!] Error: El archivo '{path}' no existe.{C.RESET}")
            return

        try:
            print(f"{C.GREY}... Procesando imagen (esto puede tardar unos segundos) ...{C.RESET}")

            # Llamada al sistema de visión
            resistor_obj = self.vision.process_image(path, debug_mode=True)

            # Mostramos resultado preliminar
            print("\n" + f"{C.CYAN}" + "-" * 40 + f"{C.RESET}")
            print(f" {C.BOLD}DETECTADO:{C.RESET} {C.GREEN}{resistor_obj.value} Ohms{C.RESET}")
            print(f" {C.BOLD}Tolerancia:{C.RESET} ±{resistor_obj.tolerance}%")
            print(f" {C.BOLD}Colores:{C.RESET}    {resistor_obj.colors}")
            print(f"{C.CYAN}" + "-" * 40 + f"{C.RESET}")

            # Menú de validación humana
            self._handle_validation_menu(resistor_obj)

        except Exception as e:
            print(f"\n{C.RED}[!] Error en Visión: {e}{C.RESET}")

    def _handle_validation_menu(self, resistor_obj: Resistor):
        while True:
            print(f"\n{C.BOLD}¿Qué deseas hacer?{C.RESET}")
            print(f"{C.GREEN}1. ACEPTAR y Guardar{C.RESET}")
            print(f"{C.YELLOW}2. CORREGIR colores manualmente{C.RESET}")
            print(f"{C.RED}3. RECHAZAR (Cancelar){C.RESET}")

            choice = input(f"{C.CYAN}>> {C.RESET}").strip()

            if choice == "1":
                new_id = self.inventory.add_component(
                    value=resistor_obj.value,
                    tolerance=resistor_obj.tolerance,
                    colors=resistor_obj.colors
                )
                print(f"\n{C.GREEN}[OK] Resistencia guardada correctamente con ID: {C.BOLD}{new_id}{C.RESET}")
                break

            elif choice == "2":
                # --- NUEVA LÓGICA DE CORRECCIÓN POR COLORES ---
                self._print_color_reference_table()

                print(f"\n{C.BOLD}Introduce los colores separados por espacio.{C.RESET}")
                print(f"Ejemplo: {C.GREY}marron negro rojo dorado{C.RESET}")

                input_str = input(f"{C.YELLOW}>> Colores: {C.RESET}").lower().strip()
                new_colors = input_str.split()

                if len(new_colors) < 3:
                    print(f"{C.RED}[!] Error: Necesitas al menos 3 colores.{C.RESET}")
                    continue

                # Recalcular valores
                val, tol = self._calculate_manual_values(new_colors)

                if val == 0.0:
                    print(f"{C.RED}[!] Error: Algún color no es válido. Revisa la tabla.{C.RESET}")
                else:
                    # Actualizar el objeto temporal
                    resistor_obj.colors = new_colors
                    resistor_obj.value = val
                    resistor_obj.tolerance = tol

                    print(f"\n{C.BLUE}[INFO] Recalculado: {C.BOLD}{val} Ω ±{tol}%{C.RESET}")
                    print(f"{C.GREY}(Selecciona opción 1 para confirmar este cambio){C.RESET}")

            elif choice == "3":
                print(f"{C.RED}[INFO] Operación cancelada. No se guardó nada.{C.RESET}")
                break
            else:
                print(f"{C.RED}Opción no válida.{C.RESET}")

    # =======================================================
    # NUEVOS MÉTODOS DE AYUDA (TABLA Y CÁLCULO)
    # =======================================================
    def _print_color_reference_table(self):
        """Muestra una 'chuleta' bonita de colores."""
        print("\n" + f"{C.MAGENTA}" + "=" * 50)
        print(" TABLA DE REFERENCIA DE COLORES")
        print("=" * 50 + f"{C.RESET}")
        print(f"{C.BOLD}Dígitos / Multiplicador:{C.RESET}")
        print(" ⚫ negro (0)   🟤 marron (1)  🔴 rojo (2)")
        print(" 🟠 naranja (3) 🟡 amarillo (4) 🟢 verde (5)")
        print(" 🔵 azul (6)    🟣 violeta (7) ⚪ gris (8)")
        print(" ⚪ blanco (9)")
        print("-" * 50)
        print(f"{C.BOLD}Tolerancia (Última banda):{C.RESET}")
        print(" 🟤 marron (1%) 🔴 rojo (2%)    🟢 verde (0.5%)")
        print(" 🟡 dorado (5%) ⚪ plateado (10%)")
        print(f"{C.MAGENTA}" + "=" * 50 + f"{C.RESET}")

    def _calculate_manual_values(self, bands):
        """
        Calcula el valor óhmico desde una lista de strings de colores.
        Replica la lógica de Vision.py pero para entrada manual.
        """
        # Mapas locales para no depender de instancias externas
        COLOR_DIGIT = {
            "negro": 0, "marron": 1, "rojo": 2, "naranja": 3, "amarillo": 4,
            "verde": 5, "azul": 6, "violeta": 7, "gris": 8, "blanco": 9
        }
        MULTIPLIER = {
            "negro": 1, "marron": 10, "rojo": 100, "naranja": 1_000,
            "amarillo": 10_000, "verde": 100_000, "azul": 1_000_000,
            "violeta": 10_000_000, "gris": 0.01, "dorado": 0.1, "plateado": 0.01
        }
        TOLERANCE = {
            "marron": 1.0, "rojo": 2.0, "verde": 0.5, "azul": 0.25,
            "violeta": 0.1, "gris": 0.05, "dorado": 5.0, "plateado": 10.0
        }

        try:
            # 1. Separar Tolerancia
            tolerance = 20.0
            calc_bands = list(bands)

            # Si la última banda es un color típico de tolerancia
            if calc_bands[-1] in TOLERANCE:
                tolerance = TOLERANCE[calc_bands[-1]]
                calc_bands.pop()  # La quitamos para calcular el valor

            if len(calc_bands) < 2: return 0.0, 0.0

            # 2. Calcular Valor
            digit1 = COLOR_DIGIT.get(calc_bands[0], 0)
            digit2 = COLOR_DIGIT.get(calc_bands[1], 0)

            mult_val = 1.0
            if len(calc_bands) >= 3:
                mult_val = MULTIPLIER.get(calc_bands[2], 1.0)

            ohms = ((digit1 * 10) + digit2) * mult_val
            return float(ohms), float(tolerance)

        except Exception:
            return 0.0, 0.0

    # =======================================================
    # FLUJO 2: CALCULAR OBJETIVO (GENÉTICO + FUZZY)
    # =======================================================
    def flow_calculate_target(self):
        print(f"\n{C.CYAN}{C.BOLD}--- MODO SOLUCIONADOR DE CIRCUITOS (IA) ---{C.RESET}")

        if self.inventory.get_total_count() < 1:
            print(f"{C.RED}[!] El inventario está vacío. Escanea resistencias primero.{C.RESET}")
            return

        try:
            target_ohms = float(input(f"{C.YELLOW}¿Qué resistencia objetivo (Ohms) necesitas?: {C.RESET}"))
        except ValueError:
            print(f"{C.RED}[!] Debes introducir un número.{C.RESET}")
            return

        # CHEQUEO DE VIABILIDAD FÍSICA
        max_possible_ohms = sum(r.value for r in self.inventory.get_all())
        if target_ohms > max_possible_ohms:
            print(f"\n{C.RED}{C.BOLD}[!] IMPOSIBLE FÍSICAMENTE:{C.RESET}")
            print(f"    Tu inventario suma un total de {C.BOLD}{max_possible_ohms:.2f} Ω{C.RESET}.")
            print(f"    No puedes alcanzar {target_ohms} Ω ni poniendo todas en serie.")
            return

        print(f"\n{C.BLUE}1. [GENÉTICO] Evolucionando circuitos para {target_ohms} Ω...{C.RESET}")

        optimizer = GeneticOptimizer(self.inventory, target_ohms)
        candidates = optimizer.run()

        if not candidates:
            print(f"{C.RED}[!] No se encontraron soluciones viables con el inventario actual.{C.RESET}")
            return

        print(f"   -> El genético encontró {C.BOLD}{len(candidates)}{C.RESET} topologías posibles.")
        print(f"{C.BLUE}2. [FUZZY] Evaluando utilidad (Precisión vs Complejidad)...{C.RESET}")

        ranked_solutions = []
        for cand in candidates:
            score = evaluar_solucion(
                error_val=cand['error'],
                cantidad_val=cand['cantidad'],
                complejidad_val=cand['complejidad']
            )
            etiqueta = clasificar_solucion(score)
            cand['score'] = score
            cand['etiqueta'] = etiqueta
            ranked_solutions.append(cand)

        ranked_solutions.sort(key=lambda x: x['score'], reverse=True)

        print("\n" + f"{C.GREEN}" + "=" * 60)
        print(f" MEJORES SOLUCIONES PARA {target_ohms} Ω (Top 3)")
        print("=" * 60 + f"{C.RESET}")

        for i, sol in enumerate(ranked_solutions[:3]):
            scheme = self._decode_chromosome_to_string(sol['chromosome'])
            label_text = sol['etiqueta'].upper()
            label_color = C.GREEN if "OPTIMA" in label_text else (C.YELLOW if "ACEPTABLE" in label_text else C.RED)
            label_display = f"{label_color}[{label_text}]{C.RESET}"

            print(f"{C.BOLD}#{i + 1}{C.RESET} {label_display} - Score Fuzzy: {C.BOLD}{sol['score']:.2f}/10{C.RESET}")
            print(f"   {C.CYAN}Esquema:{C.RESET}     {scheme}")
            print(f"   {C.CYAN}Valor Real:{C.RESET}  {sol['value']:.2f} Ω")
            err_color = C.GREEN if sol['error'] < 0.01 else C.YELLOW
            print(
                f"   {C.CYAN}Detalles:{C.RESET}    Error: {err_color}{sol['error'] * 100:.2f}%{C.RESET} | Componentes: {sol['cantidad']}")
            print(f"{C.GREY}" + "-" * 60 + f"{C.RESET}")

    # =======================================================
    # UTILIDADES
    # =======================================================
    def flow_show_inventory(self):
        print(f"\n{C.CYAN}{C.BOLD}--- INVENTARIO ACTUAL ---{C.RESET}")
        items = self.inventory.get_all()

        if not items:
            print(f"{C.GREY}(Inventario Vacío){C.RESET}")
        else:
            print(f"Total ítems: {len(items)}")
            print(f"{C.BOLD}ID\t| Valor (Ω)\t| Tolerancia\t| Colores{C.RESET}")
            print(f"{C.CYAN}" + "-" * 60 + f"{C.RESET}")

            for item in items:
                colores_str = ", ".join(item.colors) if item.colors else "N/A"
                print(
                    f"{C.BOLD}{item.id}{C.RESET}\t| {item.value}\t\t| {item.tolerance}%\t\t| {C.GREY}[{colores_str}]{C.RESET}")
            print(f"{C.CYAN}" + "-" * 60 + f"{C.RESET}")

    def _decode_chromosome_to_string(self, chromosome):
        blocks_str = []
        for block in chromosome:
            resistors = []
            for r_id in block:
                comp = self.inventory.get_component_by_id(r_id)
                if comp:
                    val_str = f"{comp.value:.0f}Ω"
                    resistors.append(f"{val_str}{C.GREY}(ID:{r_id}){C.RESET}")
                else:
                    resistors.append(f"UNK(ID:{r_id})")
            if len(resistors) > 1:
                blocks_str.append(f"({' || '.join(resistors)})")
            else:
                blocks_str.append(resistors[0])
        return " + ".join(blocks_str)