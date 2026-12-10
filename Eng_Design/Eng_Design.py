import numpy as np

# 1. Problem Definition: Pressure Vessel Design
BOUNDS = np.array([
    [1, 99],      # x1: multiplier for 0.0625 in (Shell thickness)
    [1, 99],      # x2: multiplier for 0.0625 in (Head thickness)
    [10.0, 200.0],# x3: Inner radius R (continuous)
    [10.0, 200.0] # x4: Cylinder length L (continuous)
])

def decode(ind):
    """Convert discrete multipliers x1, x2 to actual thicknesses in inches."""
    x = ind.copy()
    x[0] = np.round(x[0]) * 0.0625
    x[1] = np.round(x[1]) * 0.0625
    return x

def evaluate(ind, penalty_factor=1e6):
    """Evaluate objective function + static penalty for constraint violations."""
    x1, x2, x3, x4 = decode(ind)
    
    # Cost objective function
    cost = (0.6224 * x1 * x3 * x4 +
            1.7781 * x2 * (x3 ** 2) +
            3.1661 * (x1 ** 2) * x4 +
            19.84 * (x1 ** 2) * x3)
    
    # Inequality constraints g(x) <= 0
    g1 = -x1 + 0.0193 * x3
    g2 = -x2 + 0.00954 * x3
    g3 = -np.pi * (x3 ** 2) * x4 - (4.0 / 3.0) * np.pi * (x3 ** 3) + 1296000.0
    g4 = x4 - 240.0
    
    constraints = np.array([g1, g2, g3, g4])
    violation = np.sum(np.maximum(0.0, constraints) ** 2)
    
    return cost + penalty_factor * violation, cost, constraints

# 2. Genetic Algorithm Operators
def tournament_selection(pop, fitness, k=3):
    idx = np.random.choice(len(pop), size=k, replace=False)
    best_idx = idx[np.argmin(fitness[idx])]
    return pop[best_idx].copy()

def sbx_crossover(p1, p2, eta=15, prob=0.9):
    """Simulated Binary Crossover (SBX) for real-coded variables."""
    if np.random.rand() > prob:
        return p1.copy(), p2.copy()
    
    c1, c2 = p1.copy(), p2.copy()
    for i in range(len(p1)):
        if np.random.rand() <= 0.5 and abs(p1[i] - p2[i]) > 1e-12:
            u = np.random.rand()
            beta = (2 * u) ** (1 / (eta + 1)) if u <= 0.5 else (1 / (2 * (1 - u))) ** (1 / (eta + 1))
            c1[i] = 0.5 * ((1 + beta) * p1[i] + (1 - beta) * p2[i])
            c2[i] = 0.5 * ((1 - beta) * p1[i] + (1 + beta) * p2[i])
    return np.clip(c1, BOUNDS[:, 0], BOUNDS[:, 1]), np.clip(c2, BOUNDS[:, 0], BOUNDS[:, 1])

def polynomial_mutation(ind, eta=20, prob=0.25):
    """Polynomial mutation bounded within variable limits."""
    mutant = ind.copy()
    for i in range(len(ind)):
        if np.random.rand() < prob:
            low, high = BOUNDS[i]
            u = np.random.rand()
            delta = (2 * u) ** (1 / (eta + 1)) - 1 if u < 0.5 else 1 - (2 * (1 - u)) ** (1 / (eta + 1))
            mutant[i] += delta * (high - low)
    return np.clip(mutant, BOUNDS[:, 0], BOUNDS[:, 1])

# 3. Main GA Loop
def run_ga(pop_size=80, generations=300, seed=42):
    np.random.seed(seed)
    dim = len(BOUNDS)
    pop = np.random.uniform(BOUNDS[:, 0], BOUNDS[:, 1], size=(pop_size, dim))
    
    best_ind = None
    best_fitness = np.inf

    for gen in range(generations):
        results = [evaluate(ind) for ind in pop]
        fitness = np.array([r[0] for r in results])
        
        min_idx = np.argmin(fitness)
        if fitness[min_idx] < best_fitness:
            best_fitness = fitness[min_idx]
            best_ind = pop[min_idx].copy()
            
        # Elitism: preserve the single best solution
        new_pop = [best_ind.copy()]
        
        while len(new_pop) < pop_size:
            p1 = tournament_selection(pop, fitness)
            p2 = tournament_selection(pop, fitness)
            c1, c2 = sbx_crossover(p1, p2)
            new_pop.append(polynomial_mutation(c1))
            if len(new_pop) < pop_size:
                new_pop.append(polynomial_mutation(c2))
                
        pop = np.array(new_pop)

    _, final_cost, final_constraints = evaluate(best_ind)
    x_opt = decode(best_ind)
    print("Name: Paspula Nitish Kumar")
    print("USN:1BM24CS199")
    
    print("=== Optimal Pressure Vessel Design ===")
    print(f"Shell Thickness (Ts) : {x_opt[0]:.4f} in")
    print(f"Head Thickness  (Th) : {x_opt[1]:.4f} in")
    print(f"Inner Radius    (R)  : {x_opt[2]:.4f} in")
    print(f"Cylinder Length (L)  : {x_opt[3]:.4f} in")
    print(f"Minimum Cost         : ${final_cost:.2f}")
    print(f"Max Constraint Viol. : {np.max(np.maximum(0, final_constraints)):.6f}")

if __name__ == "__main__":
    run_ga()
