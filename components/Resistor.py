from dataclasses import dataclass, field
from typing import List

@dataclass
class Resistor:
    id: int
    value: float          # Ohmios
    tolerance: float      # %
    colors: List[str] = field(default_factory=list)

    def __repr__(self):
        return f"<Resistor ID:{self.id} | {self.value}Ω ±{self.tolerance}%>"