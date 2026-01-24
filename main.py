import os
from components.Vision import Vision
from components.Inventory import Inventory
from components.GeneticCircuit import GeneticCircuit


# --------------------------
# Convertir input a ohmios
# --------------------------
def parse_resistor_input(val_str):
    val_str = val_str.replace("Ω", "").replace(" ", "").lower()
    if "k" in val_str:
        return float(val_str.replace("k", "")) * 1e3
    elif "m" in val_str:
        return float(val_str.replace("m", "")) * 1e6
    else:
        return float(val_str)


# --------------------------
# Crear inventario desde imágenes
# --------------------------
def make_inventory_from_images(folder="images"):
    inventory = Inventory()
    vision = Vision()

    files = [
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".png", ".jpeg"))
    ]

    if not files:
        print("No hay imágenes en la carpeta", folder)
        return inventory

    print(f"Procesando {len(files)} imágenes...")

    for f in files:
        path = os.path.join(folder, f)
        img_crop = vision.crop_straighten_convex(path)

        if img_crop is None:
            print(f"No se pudo procesar {f}")
            continue

        # 🔧 posiciones de bandas (placeholder simple)
        h, w, _ = img_crop.shape
        x_peaks = [
            int(w * 0.2),
            int(w * 0.4),
            int(w * 0.6),
            int(w * 0.8),
        ]

        resistor = vision.detect_resistor(img_crop, x_peaks)
        inventory.add_resistor(resistor)

    print("Inventario completado.")
    return inventory


# --------------------------
# Mostrar inventario
# --------------------------
def show_inventory(inventory):
    print("----- Inventario de Resistencias -----")
    if not inventory.resistors:
        print("Inventario vacío")
        return

    for i, r in enumerate(inventory.resistors):
        print(f"{i+1}. {r.valor} Ω - Bandas: {r.bandas}")


# --------------------------
# Menú principal
# --------------------------
def main():
    inventory = Inventory()

    while True:
        print("\n--- Menú SmartCircuit ---")
        print("1. Hacer inventario de resistencias (carpeta images)")
        print("2. Mostrar inventario")
        print("3. Buscar combinación para resistencia objetivo")
        print("0. Salir")

        choice = input("Elige una opción: ")

        if choice == "1":
            inventory = make_inventory_from_images("images")

        elif choice == "2":
            show_inventory(inventory)

        elif choice == "3":
            if not inventory.resistors:
                print("Primero haz el inventario (opción 1)")
                continue

            target_str = input(
                "Ingresa la resistencia objetivo (ej: 4700, 4.7k, 1M): "
            )
            target = parse_resistor_input(target_str)

            print(f"Resistencia objetivo: {target:.2f} Ω")

            # 🧬 Motor genético + fuzzy
            ga = GeneticCircuit(inventory)
            best_solution, fitness = ga.run(target)

            print("\nMejor combinación encontrada:")
            print(ga.display_solution(best_solution))
            print(f"Fitness (menor es mejor): {fitness:.3f}")

        elif choice == "0":
            print("Saliendo...")
            break

        else:
            print("Opción inválida.")


if __name__ == "__main__":
    main()
