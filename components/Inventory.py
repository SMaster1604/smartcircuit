from .Resistor import Resistor

class Inventory:
    def __init__(self):
        self.resistors = []

    def add_resistor(self, r: Resistor):
        if r.valor == "Error":
            print("Resistor descartado (valor inválido)")
            return

        self.resistors.append(r)
        print(f"Resistor añadido: {r.valor} {r.bandas}")

    def list_inventory(self):
        print("----- Inventario de Resistencias -----")
        if not self.resistors:
            print("Inventario vacío")
        for i, r in enumerate(self.resistors):
            print(f"{i+1}. {r}")

    # --------------------------
    # Convertir valores a Ohm
    # --------------------------
    def get_values_ohm(self):
        def to_ohm(val_str):
            val_str = val_str.replace("Ω", "").replace(" ", "")
            if "k" in val_str:
                return float(val_str.replace("k","")) * 1e3
            elif "M" in val_str:
                return float(val_str.replace("M","")) * 1e6
            else:
                return float(val_str)

        return [to_ohm(r.valor) for r in self.resistors]
