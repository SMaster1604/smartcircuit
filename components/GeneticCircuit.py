import random
from components.Inventory import Inventory
from components.Fuzzy import Fuzzy

class GeneticCircuit:
    def __init__(self, inventory: Inventory, population_size=50, generations=100, mutation_rate=0.2, max_resistors=6):
        self.inventory = inventory
        self.values = inventory.get_values_ohm()
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.max_resistors = max_resistors
        self.fuzzy = Fuzzy()

    # --------------------------
    # Complejidad
    # --------------------------
    def calcular_complejidad(self, individual):
        n = len(individual)
        paralelos = sum(1 for _, c in individual if c == 'P')
        return min(3.0, 0.4 * n + 0.6 * paralelos)

    # --------------------------
    # Fitness
    # --------------------------
    def fitness(self, individual, target):
        if not individual:
            return float('inf')

        total = individual[0][0]

        for val, conn in individual[1:]:
            if val <= 0 or total <= 0:
                return float('inf')

            if conn == 'S':
                total += val
            else:
                denom = (1 / total + 1 / val)
                if denom == 0:
                    return float('inf')
                total = 1 / denom

        error_norm = min(1.0, abs(target - total) / target)
        cantidad = len(individual)
        complejidad = self.calcular_complejidad(individual)

        score = self.fuzzy.evaluate(error_norm, cantidad, complejidad)

        return 10 - score

    # --------------------------
    # Crear individuo
    # --------------------------
    def create_individual(self):
        length = random.randint(1, min(self.max_resistors, len(self.values)))
        resistors = random.choices(self.values, k=length)
        connections = [random.choice(['S','P']) for _ in range(length-1)]

        individual = [(resistors[0], 'S')]
        for val, conn in zip(resistors[1:], connections):
            individual.append((val, conn))

        return individual

    # --------------------------
    # Crossover
    # --------------------------
    def crossover(self, parent1, parent2):
        if len(parent1) < 2 or len(parent2) < 2:
            return parent1[:]

        point = random.randint(1, min(len(parent1), len(parent2))-1)
        child = parent1[:point] + parent2[point:]

        return child[:self.max_resistors]

    # --------------------------
    # Mutación
    # --------------------------
    def mutate(self, individual):
        idx = random.randint(0, len(individual)-1)

        if random.random() < 0.5:
            individual[idx] = (random.choice(self.values), individual[idx][1])
        else:
            if idx > 0:
                individual[idx] = (individual[idx][0], random.choice(['S','P']))

        return individual[:self.max_resistors]

    # --------------------------
    # Selección torneo
    # --------------------------
    def tournament_selection(self, population, target, k=3):
        selected = random.sample(population, k)
        selected.sort(key=lambda ind: self.fitness(ind, target))
        return selected[0]

    # --------------------------
    # Ejecutar GA
    # --------------------------
    def run(self, target):
        population = [self.create_individual() for _ in range(self.population_size)]
        best_solution = None
        best_fitness = float('inf')

        for _ in range(self.generations):
            new_population = []

            for _ in range(self.population_size):
                parent1 = self.tournament_selection(population, target)
                parent2 = self.tournament_selection(population, target)

                child = self.crossover(parent1, parent2)

                if random.random() < self.mutation_rate:
                    child = self.mutate(child)

                new_population.append(child)

            population = new_population

            for ind in population:
                fit = self.fitness(ind, target)
                if fit < best_fitness:
                    best_fitness = fit
                    best_solution = ind

        return best_solution, best_fitness

    # --------------------------
    # Mostrar solución
    # --------------------------
    def display_solution(self, solution):
        if not solution:
            return "No hay solución"

        s = f"{solution[0][0]:.2f} Ω"
        for val, conn in solution[1:]:
            s += f" -{conn}- {val:.2f} Ω"

        return s
