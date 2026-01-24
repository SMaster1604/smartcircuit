import sys
from controller import SystemController


def main():
    # Instanciamos el controlador una sola vez
    app = SystemController()

    while True:
        try:
            print("\n" + "=" * 40)
            print("   SISTEMA INTELIGENTE DE CIRCUITOS")
            print("=" * 40)
            print("1. [VISIÓN] Escanear y Añadir Resistencia")
            print("2. [IA] Calcular Circuito Objetivo (Genético + Fuzzy)")
            print("3. [DATA] Ver Inventario Actual")
            print("4. Salir")
            print("-" * 40)

            opcion = input(">> Selecciona una opción: ").strip()

            if opcion == "1":
                app.flow_add_resistor()
            elif opcion == "2":
                app.flow_calculate_target()
            elif opcion == "3":
                app.flow_show_inventory()
            elif opcion == "4":
                print("\nCerrando sistema... ¡Hasta luego!")
                sys.exit()
            else:
                print("\n[!] Opción no válida. Intenta de nuevo.")

        except KeyboardInterrupt:
            print("\n\nCierre forzado detectado. Saliendo...")
            sys.exit()
        except Exception as e:
            print(f"\n[ERROR CRÍTICO] Ocurrió un error inesperado: {e}")


if __name__ == "__main__":
    main()