import sys
from controller import SystemController

# ============================================================
# 1. CONFIGURACIÓN DE ESTILOS Y COLORES (UI)
# ============================================================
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

# ============================================================
# 2. FUNCIÓN PRINCIPAL (ENTRY POINT)
# ============================================================
def main():
    # 2.1. INICIALIZACIÓN DEL CONTROLADOR
    app = SystemController()

    # Generación de Arte ASCII para la interfaz
    r_wire = f"{C.GREY}-{C.RESET}"
    r_body = f"{C.YELLOW}{{{C.RESET} {C.MAGENTA}|  |  |  |{C.RESET} {C.YELLOW}}}{C.RESET}"
    resistor_art = f"{r_wire}{r_body}{r_wire}"

    # 2.2. BUCLE PRINCIPAL DE LA APLICACIÓN
    while True:
        try:
            # Renderizado del Menú Principal
            print("\n" + f"{C.CYAN}" + "=" * 52 + f"{C.RESET}")
            print(f"   {resistor_art}  {C.BOLD}SMART CIRCUIT{C.RESET}  {resistor_art}")
            print(f"        {C.CYAN}SISTEMA INTELIGENTE DE CIRCUITOS{C.RESET}")
            print(f"{C.CYAN}" + "=" * 52 + f"{C.RESET}")

            # Opciones
            print(f"{C.GREEN}1.{C.RESET} [{C.MAGENTA}VISIÓN{C.RESET}] Escanear y Añadir Resistencia")
            print(f"{C.GREEN}2.{C.RESET} [{C.BLUE} I A  {C.RESET}] Calcular Circuito Objetivo (Genético + Fuzzy)")
            print(f"{C.GREEN}3.{C.RESET} [{C.YELLOW}DATA  {C.RESET}] Ver Inventario Actual")
            print(f"{C.GREEN}4.{C.RESET} {C.GREY}Salir{C.RESET}")
            print(f"{C.CYAN}" + "-" * 52 + f"{C.RESET}")

            # 2.3. MANEJO DE ENTRADA DEL USUARIO
            opcion = input(f"{C.BOLD}>> Selecciona una opción: {C.RESET}").strip()

            if opcion == "1":
                app.flow_add_resistor()
            elif opcion == "2":
                app.flow_calculate_target()
            elif opcion == "3":
                app.flow_show_inventory()
            elif opcion == "4":
                print(f"\n{C.MAGENTA}Cerrando sistema... ¡Hasta luego! 👋{C.RESET}")
                sys.exit()
            else:
                print(f"\n{C.RED}[!] Opción no válida. Intenta de nuevo.{C.RESET}")

        # 2.4. MANEJO DE ERRORES Y SALIDA
        except KeyboardInterrupt:
            print(f"\n\n{C.RED}{C.BOLD}Cierre forzado detectado. Saliendo...{C.RESET}")
            sys.exit()
        except Exception as e:
            print(f"\n{C.RED}{C.BOLD}[ERROR CRÍTICO] Ocurrió un error inesperado: {e}{C.RESET}")

# ============================================================
# 3. EJECUCIÓN
# ============================================================
if __name__ == "__main__":
    main()