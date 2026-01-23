# components/Resistor.py
class Resistor:
    def __init__(self, valor, bandas):
        self.valor = valor
        self.bandas = bandas
        self.tolerancia = bandas[-1]

    def __str__(self):
        return f"{self.valor} Ω - Bandas: {self.bandas}"
