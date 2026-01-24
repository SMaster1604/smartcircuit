import os

from components.Fuzzy import evaluar_solucion, clasificar_solucion
from components.Genetic import GeneticOptimizer
from components.Inventory import Inventory
# Imports corregidos según tu estructura de carpetas
from components.Resistor import Resistor
from components.Vision import VisionSystem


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
        """
        Genera un inventario ficticio con resistencias comunes
        para poder probar el Genético sin escanear 50 veces.
        """
        print(f"{C.BLUE}>> [DEBUG] Generando banco de resistencias de prueba...{C.RESET}")

        # Formato: (Valor en Ohmios, Cantidad a generar)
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
        path = path.replace('"', '').replace("'", "")  # Limpieza de comillas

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
            print(f"{C.YELLOW}2. CORREGIR valor manualmente{C.RESET}")
            print(f"{C.RED}3. RECHAZAR (Cancelar){C.RESET}")

            choice = input(f"{C.CYAN}>> {C.RESET}").strip()

            if choice == "1":
                # Guardamos en inventario
                new_id = self.inventory.add_component(
                    value=resistor_obj.value,
                    tolerance=resistor_obj.tolerance,
                    colors=resistor_obj.colors
                )
                print(f"\n{C.GREEN}[OK] Resistencia guardada correctamente con ID: {C.BOLD}{new_id}{C.RESET}")
                break

            elif choice == "2":
                try:
                    new_val = float(input(f"{C.YELLOW}Introduce el valor real en Ohms: {C.RESET}"))
                    resistor_obj.value = new_val
                    print(
                        f"{C.BLUE}[INFO] Valor actualizado a {new_val} Ohms. (Recuerda elegir opción 1 para guardar){C.RESET}")
                except ValueError:
                    print(f"{C.RED}[!] Por favor, introduce un número válido.{C.RESET}")

            elif choice == "3":
                print(f"{C.RED}[INFO] Operación cancelada. No se guardó nada.{C.RESET}")
                break
            else:
                print(f"{C.RED}Opción no válida.{C.RESET}")

    # =======================================================
    # FLUJO 2: CALCULAR OBJETIVO (GENÉTICO + FUZZY)
    # =======================================================
    def flow_calculate_target(self):
        print(f"\n{C.CYAN}{C.BOLD}--- MODO SOLUCIONADOR DE CIRCUITOS (IA) ---{C.RESET}")

        # Verificar si hay stock suficiente para hacer algo
        if self.inventory.get_total_count() < 1:
            print(f"{C.RED}[!] El inventario está vacío. Escanea resistencias primero.{C.RESET}")
            return

        try:
            target_ohms = float(input(f"{C.YELLOW}¿Qué resistencia objetivo (Ohms) necesitas?: {C.RESET}"))
        except ValueError:
            print(f"{C.RED}[!] Debes introducir un número.{C.RESET}")
            return

        print(f"\n{C.BLUE}1. [GENÉTICO] Evolucionando circuitos para {target_ohms} Ω...{C.RESET}")

        # OBTENER DATOS PARA EL GENÉTICO
        optimizer = GeneticOptimizer(self.inventory, target_ohms)
        candidates = optimizer.run()

        if not candidates:
            print(f"{C.RED}[!] No se encontraron soluciones viables con el inventario actual.{C.RESET}")
            return

        print(f"   -> El genético encontró {C.BOLD}{len(candidates)}{C.RESET} topologías posibles.")
        print(f"{C.BLUE}2. [FUZZY] Evaluando utilidad (Precisión vs Complejidad)...{C.RESET}")

        # Fuzzy evalúa cuál es la mejor "físicamente"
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

        # Ordenar por Score Fuzzy (de mayor a menor)
        ranked_solutions.sort(key=lambda x: x['score'], reverse=True)

        # Mostrar TOP 3 resultados
        print("\n" + f"{C.GREEN}" + "=" * 60)
        print(f" MEJORES SOLUCIONES PARA {target_ohms} Ω (Top 3)")
        print("=" * 60 + f"{C.RESET}")

        for i, sol in enumerate(ranked_solutions[:3]):
            scheme = self._decode_chromosome_to_string(sol['chromosome'])
            label_text = sol['etiqueta'].upper()

            # Asignar color a la etiqueta según calidad
            label_color = C.GREEN if "OPTIMA" in label_text else (C.YELLOW if "ACEPTABLE" in label_text else C.RED)
            label_display = f"{label_color}[{label_text}]{C.RESET}"

            print(f"{C.BOLD}#{i + 1}{C.RESET} {label_display} - Score Fuzzy: {C.BOLD}{sol['score']:.2f}/10{C.RESET}")
            print(f"   {C.CYAN}Esquema:{C.RESET}     {scheme}")
            print(f"   {C.CYAN}Valor Real:{C.RESET}  {sol['value']:.2f} Ω")

            # Colorear error si es muy bajo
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
            # Encabezado de tabla con fondo o negrita
            print(f"{C.BOLD}ID\t| Valor (Ω)\t| Tolerancia\t| Colores{C.RESET}")
            print(f"{C.CYAN}" + "-" * 60 + f"{C.RESET}")

            for item in items:
                colores_str = ", ".join(item.colors) if item.colors else "N/A"
                # ID en negrita, Valor en blanco
                print(
                    f"{C.BOLD}{item.id}{C.RESET}\t| {item.value}\t\t| {item.tolerance}%\t\t| {C.GREY}[{colores_str}]{C.RESET}")
            print(f"{C.CYAN}" + "-" * 60 + f"{C.RESET}")

    def _decode_chromosome_to_string(self, chromosome):
        """Convierte [[0, 2], [5]] en texto ' (R0||R2) + R5 ' """
        blocks_str = []
        for block in chromosome:
            resistors = []
            for r_id in block:
                comp = self.inventory.get_component_by_id(r_id)
                if comp:
                    val_str = f"{comp.value:.0f}Ω"
                    # ID en gris para no molestar
                    resistors.append(f"{val_str}{C.GREY}(ID:{r_id}){C.RESET}")
                else:
                    resistors.append(f"UNK(ID:{r_id})")

            if len(resistors) > 1:
                # Paralelo
                blocks_str.append(f"({' || '.join(resistors)})")
            else:
                blocks_str.append(resistors[0])

        return " + ".join(blocks_str)
