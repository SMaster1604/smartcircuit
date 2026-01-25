import copy
import random


class GeneticOptimizer:
    # ============================================================
    # 1. CONFIGURACIÓN E INICIALIZACIÓN
    # ============================================================
    def __init__(self, inventory_instance, target_ohm):
        self.inventory = inventory_instance
        self.target = float(target_ohm)

        # Configuración
        self.pop_size = 100
        self.mutation_rate = 0.2
        self.max_generations = 60

        self.all_ids = self.inventory.get_all_ids()

    # ============================================================
    # 2. EVALUACIÓN Y FITNESS
    # ============================================================
    def _calculate_ohm(self, chromosome):
        total_resistance = 0.0
        for block in chromosome:
            if not block: continue
            conductance = 0.0
            for r_id in block:
                comp = self.inventory.get_component_by_id(r_id)
                if comp and comp.value > 0:
                    conductance += 1.0 / comp.value

            if conductance > 0:
                total_resistance += (1.0 / conductance)
        return total_resistance

    def _calculate_complexity(self, chromosome):
        complexity = 1.0
        resistor_count = sum(len(b) for b in chromosome)

        complexity += (resistor_count * 0.1)

        for block in chromosome:
            if len(block) > 1:
                complexity += 0.4

        return min(3.0, complexity)

    def _fitness(self, chromosome):
        if not chromosome: return 0.0

        flat_ids = [rid for block in chromosome for rid in block]
        if len(flat_ids) != len(set(flat_ids)): return 0.0

        val_calc = self._calculate_ohm(chromosome)

        if self.target == 0: return 0.0
        error_rel = abs(self.target - val_calc) / self.target

        return 1.0 / (1.0 + error_rel)

    # ============================================================
    # 3. OPERADORES GENÉTICOS
    # ============================================================
    def _get_available_ids(self, chromosome):
        used = set(rid for block in chromosome for rid in block)
        return list(set(self.all_ids) - used)

    def _create_individual(self):
        if not self.all_ids: return []
        count = random.randint(1, min(4, len(self.all_ids)))
        selected = random.sample(self.all_ids, count)
        chrom = []
        i = 0
        while i < len(selected):
            if i + 1 < len(selected) and random.random() > 0.5:
                chrom.append([selected[i], selected[i + 1]])
                i += 2
            else:
                chrom.append([selected[i]])
                i += 1
        return chrom

    def _mutate(self, ind):
        new_ind = copy.deepcopy(ind)
        available = self._get_available_ids(new_ind)
        action = random.choice(['swap', 'add', 'remove'])

        if action == 'swap' and available and new_ind:
            block = random.choice(new_ind)
            if block: block[random.randint(0, len(block) - 1)] = random.choice(available)
        elif action == 'add' and available:
            new_id = random.choice(available)
            if new_ind and random.random() > 0.5:
                random.choice(new_ind).append(new_id)
            else:
                new_ind.append([new_id])
        elif action == 'remove' and new_ind:
            if sum(len(b) for b in new_ind) > 1:
                b = random.choice(new_ind)
                if b: b.pop(0)  # Simplificado
                if not b: new_ind.remove(b)
        return new_ind

    def _crossover(self, p1, p2):
        if not p1 or not p2: return p1
        cut = random.randint(0, len(p1))
        child = p1[:cut] + p2[cut:]
        # Limpieza rápida de duplicados
        seen = set()
        clean = []
        for b in child:
            new_b = [r for r in b if r not in seen and not seen.add(r)]
            if new_b: clean.append(new_b)
        return clean

    # ============================================================
    # 4. EJECUCIÓN DEL ALGORITMO
    # ============================================================
    def run(self):
        """Devuelve candidatos listos para el Fuzzy."""
        if not self.all_ids: return []

        population = [self._create_individual() for _ in range(self.pop_size)]
        hall_of_fame = {}  # Para guardar únicos

        for _ in range(self.max_generations):
            scored = [(ind, self._fitness(ind)) for ind in population]
            scored.sort(key=lambda x: x[1], reverse=True)

            # Guardar candidato único
            best_ind, best_fit = scored[0]
            if best_fit > 0:
                hall_of_fame[str(best_ind)] = best_ind

            # Selección y Evolución simple
            next_gen = [ind for ind, fit in scored[:2]]  # Elitismo
            while len(next_gen) < self.pop_size:
                # Cruce y mutación simplificado
                p1 = random.choice(scored[:10])[0]
                p2 = random.choice(scored[:10])[0]
                child = self._mutate(self._crossover(p1, p2))
                next_gen.append(child)
            population = next_gen

        # PREPARACION DATOS PARA FUZZY
        results = []
        for _, ind in hall_of_fame.items():
            val = self._calculate_ohm(ind)
            err = abs(self.target - val) / self.target
            count = sum(len(b) for b in ind)
            comp = self._calculate_complexity(ind)

            results.append({
                'chromosome': ind,
                'value': val,
                'error': min(1.0, err),
                'cantidad': count,
                'complejidad': comp
            })

        return results