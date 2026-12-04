
import random

# ==========================================
# 1. DEFINE THE WATER DISTRIBUTION NETWORK
# ==========================================

random.seed(42)

# Each pipe: (node1, node2): (installation_cost, head_loss)
pipes = {
    ("R", "J1"): (4, 2),
    ("R", "J2"): (5, 1),
    ("J1", "A"): (3, 4),
    ("J2", "A"): (2, 2),
    ("J1", "B"): (4, 3),
    ("J2", "B"): (3, 2),
    ("J1", "J2"): (1, 1),
}

reservoir = "R"
consumers = ["A", "B"]

reservoir_head = 30
minimum_pressure = 25

# ACO parameters
num_ants = 20
iterations = 100
alpha = 1.0       # Importance of pheromone
beta = 2.0        # Importance of low-cost routes
evaporation = 0.3
Q = 100.0

# ==========================================
# 2. BUILD THE GRAPH
# ==========================================

graph = {}

for (u, v), (cost, loss) in pipes.items():
    graph.setdefault(u, []).append(v)
    graph.setdefault(v, []).append(u)


def edge_key(u, v):
    """Give each undirected pipe a consistent key."""
    return tuple(sorted((u, v)))


# Initially, every pipe has equal pheromone.
pheromone = {
    edge_key(u, v): 1.0
    for u, v in pipes
}


def pipe_data(u, v):
    """Return cost and head loss for a pipe."""
    return pipes.get((u, v), pipes.get((v, u)))


# ==========================================
# 3. FIND POSSIBLE ROUTES
# ==========================================

def find_paths(current, target, visited=None):
    """Find all simple paths from reservoir to a consumer."""
    if visited is None:
        visited = [current]

    if current == target:
        return [visited]

    paths = []

    for neighbor in graph[current]:
        if neighbor not in visited:
            paths.extend(
                find_paths(neighbor, target, visited + [neighbor])
            )

    return paths


# Keep only routes that satisfy the pressure constraint.
feasible_paths = {}

for consumer in consumers:
    feasible_paths[consumer] = []

    for path in find_paths(reservoir, consumer):
        total_loss = sum(
            pipe_data(path[i], path[i + 1])[1]
            for i in range(len(path) - 1)
        )

        pressure = reservoir_head - total_loss

        if pressure >= minimum_pressure:
            feasible_paths[consumer].append(path)

    if not feasible_paths[consumer]:
        raise ValueError(
            f"No feasible route to consumer {consumer}"
        )


# ==========================================
# 4. LET AN ANT CHOOSE A ROUTE
# ==========================================

def choose_path(paths):
    weights = []

    for path in paths:
        cost = sum(
            pipe_data(path[i], path[i + 1])[0]
            for i in range(len(path) - 1)
        )

        keys = [
            edge_key(path[i], path[i + 1])
            for i in range(len(path) - 1)
        ]

        # Average pheromone makes longer paths
        # less dominant merely because they have
        # more edges.
        tau = sum(pheromone[k] for k in keys) / len(keys)

        weight = (tau ** alpha) * ((1.0 / cost) ** beta)
        weights.append(weight)

    return random.choices(paths, weights=weights, k=1)[0]


# ==========================================
# 5. CALCULATE NETWORK COST AND PRESSURE
# ==========================================

def evaluate_design(routes):
    # Shared pipes are paid for only once.
    selected_edges = set()

    for path in routes.values():
        for i in range(len(path) - 1):
            selected_edges.add(
                edge_key(path[i], path[i + 1])
            )

    total_cost = sum(
        pipes.get(edge, pipes.get((edge[1], edge[0])))[0]
        for edge in selected_edges
    )

    pressures = {}

    for consumer, path in routes.items():
        total_loss = sum(
            pipe_data(path[i], path[i + 1])[1]
            for i in range(len(path) - 1)
        )

        pressures[consumer] = reservoir_head - total_loss

    feasible = all(
        pressure >= minimum_pressure
        for pressure in pressures.values()
    )

    return total_cost, pressures, selected_edges, feasible


# ==========================================
# 6. RUN ANT COLONY OPTIMIZATION
# ==========================================

best_routes = None
best_cost = float("inf")
best_pressures = None

for iteration in range(iterations):

    ant_solutions = []

    for ant in range(num_ants):
        routes = {}

        # Each ant finds a route to every consumer.
        for consumer in consumers:
            routes[consumer] = choose_path(
                feasible_paths[consumer]
            )

        cost, pressures, edges, feasible = evaluate_design(routes)

        if feasible:
            ant_solutions.append((cost, routes, edges))

            if cost < best_cost:
                best_cost = cost
                best_routes = routes.copy()
                best_pressures = pressures.copy()

    # Evaporate old pheromone.
    for key in pheromone:
        pheromone[key] *= (1 - evaporation)

    # Reward better solutions with more pheromone.
    for cost, routes, edges in ant_solutions:
        deposit = Q / cost

        for edge in edges:
            pheromone[edge] += deposit

    if (iteration + 1) % 20 == 0:
        print(
            f"Iteration {iteration + 1}: "
            f"Best cost = {best_cost}"
        )


# ==========================================
# 7. DISPLAY THE BEST SOLUTION
# ==========================================

print("\n===== BEST WATER DISTRIBUTION DESIGN =====")

if best_routes is None:
    print("No feasible design found.")
else:
    for consumer, path in best_routes.items():
        print(f"Route to {consumer}: {' -> '.join(path)}")
        print(f"Pressure at {consumer}: {best_pressures[consumer]} m")

    print(f"\nTotal pipe installation cost: {best_cost}")
    print("All pressure constraints satisfied.")
