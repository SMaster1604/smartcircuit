from typing import List, Dict, Optional

from components.Resistor import Resistor  # Asegúrate que la ruta de import es correcta


class Inventory:
    def __init__(self):
        # Almacenamiento: Diccionario { ID: Objeto_Resistor }
        self.components: Dict[int, Resistor] = {}
        self._id_counter = 0

    def add_component(self, value: float, tolerance: float, colors: List[str] = None) -> int:
        new_id = self._id_counter

        new_item = Resistor(
            id=new_id,
            value=float(value),
            tolerance=float(tolerance),
            colors=colors if colors else []
            # power eliminado según tu modelo
        )

        self.components[new_id] = new_item
        self._id_counter += 1

        return new_id

    def remove_component(self, component_id: int) -> bool:
        if component_id in self.components:
            del self.components[component_id]
            return True
        return False

    def get_component_by_id(self, component_id: int) -> Optional[Resistor]:
        return self.components.get(component_id)

    def get_all(self) -> List[Resistor]:
        # Devuelve una lista de OBJETOS Resistor
        return list(self.components.values())

    def clear_inventory(self):
        self.components.clear()
        self._id_counter = 0

    # --- MÉTODOS QUE FALTABAN (Y CAUSABAN EL ERROR) ---

    def get_total_count(self) -> int:
        """Necesario para que el Controller sepa si hay stock."""
        return len(self.components)

    def get_all_ids(self) -> List[int]:
        """Necesario para que el Genético sepa qué IDs usar."""
        return list(self.components.keys())
