from typing import List, Dict, Optional
from models import Resistor


class Inventory:
    def __init__(self):
        self.components: Dict[int, Resistor] = {}
        self._id_counter = 0

    # Eliminamos el argumento 'power' de aquí
    def add_component(self, value: float, tolerance: float, colors: List[str] = None) -> int:
        new_id = self._id_counter

        new_item = Resistor(
            id=new_id,
            value=float(value),
            tolerance=float(tolerance),
            colors=colors if colors else []
            # power eliminado del constructor
        )

        self.components[new_id] = new_item
        self._id_counter += 1

        return new_id

    # El resto de métodos (remove, get, etc.) siguen igual...
    def get_component_by_id(self, component_id: int) -> Optional[Resistor]:
        return self.components.get(component_id)

    def get_all(self) -> List[Resistor]:
        return list(self.components.values())

    def clear_inventory(self):
        self.components.clear()
        self._id_counter = 0