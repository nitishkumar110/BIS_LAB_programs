
import numpy as np

# -----------------------------------------
# STEP 1: CLOUD RESOURCE CONFIGURATION
# -----------------------------------------

# Total available cloud resources
total_cpu = 16
total_ram = 64

# Virtual machines
vms = ["VM1", "VM2", "VM3"]

# Minimum resource requirements
min_cpu = np.array([2, 4, 2], dtype=float)
min_ram = np.array([8, 16, 8], dtype=float)

# Resource allocation cost per unit
cpu_rate = np.array([0.12, 0.10, 0.08])
ram_rate = np.array([0.010, 0.012, 0.009])


# -----------------------------------------
# STEP 2: GWO PARAMETERS
# -----------------------------------------

np.random.seed(42)

num_wolves = 20
iterations = 50
dimensions = 6


# -----------------------------------------
# STEP 3: REPAIR RESOURCE ALLOCATION
# -----------------------------------------

def repair_group(values, minimum, total):

    values = np.maximum(values, minimum)

    remaining = total - np.sum(minimum)

    weights = np.maximum(values - minimum, 0)

    if np.sum(weights) == 0:
        weights = np.ones(len(values))

    allocation = minimum + remaining * (
        weights / np.sum(weights)
    )

    return allocation


def repair(position):

    cpu = repair_group(
        position[:3], min_cpu, total_cpu
    )

    ram = repair_group(
        position[3:], min_ram, total_ram
    )

    return np.concatenate([cpu, ram])


# -----------------------------------------
# STEP 4: FITNESS FUNCTION
# -----------------------------------------

def fitness(position):

    position = repair(position)

    cpu = position[:3]
    ram = position[3:]

    # Resource utilization
    cpu_util = cpu / 8
    ram_util = ram / 32

    # Resource allocation cost
    cost = (
        np.sum(cpu * cpu_rate) +
        np.sum(ram * ram_rate)
    )

    # Load balancing
    imbalance = (
        np.std(cpu_util) +
        np.std(ram_util)
    )

    # Total fitness
    return cost + 2.0 * imbalance


# -----------------------------------------
# STEP 5: INITIALIZE GREY WOLVES
# -----------------------------------------

wolves = np.array([
    repair(
        np.concatenate([
            np.random.uniform(2, 8, 3),
            np.random.uniform(8, 32, 3)
        ])
    )
    for _ in range(num_wolves)
])


# -----------------------------------------
# STEP 6: GREY WOLF OPTIMIZATION
# -----------------------------------------

print("Starting Grey Wolf Optimization...")

for iteration in range(iterations):

    scores = np.array([
        fitness(wolf) for wolf in wolves
    ])

    # Select Alpha, Beta and Delta wolves
    sorted_indices = np.argsort(scores)

    alpha = wolves[sorted_indices[0]].copy()
    beta = wolves[sorted_indices[1]].copy()
    delta = wolves[sorted_indices[2]].copy()

    # Decreasing control parameter
    a = 2 - 2 * iteration / (iterations - 1)

    new_wolves = []

    for wolf in wolves:

        candidates = []

        for leader in [alpha, beta, delta]:

            r1 = np.random.random(dimensions)
            r2 = np.random.random(dimensions)

            A = 2 * a * r1 - a
            C = 2 * r2

            D = np.abs(C * leader - wolf)

            new_position = leader - A * D

            candidates.append(new_position)

        # Average the three leader positions
        updated_position = np.mean(
            candidates, axis=0
        )

        updated_position = repair(updated_position)

        new_wolves.append(updated_position)

    wolves = np.array(new_wolves)

    if (iteration + 1) % 10 == 0:
        print(
            "Iteration:",
            iteration + 1,
            "| Best Fitness:",
            round(fitness(alpha), 4)
        )


# -----------------------------------------
# STEP 7: FIND BEST SOLUTION
# -----------------------------------------

scores = np.array([
    fitness(wolf) for wolf in wolves
])

best_index = np.argmin(scores)

best_solution = repair(wolves[best_index])

best_cpu = best_solution[:3]
best_ram = best_solution[3:]

best_fitness = fitness(best_solution)


# -----------------------------------------
# STEP 8: DISPLAY CLOUD RESOURCE ALLOCATION
# -----------------------------------------

print("\n===================================")
print(" OPTIMAL CLOUD RESOURCE ALLOCATION")
print("===================================")

for i in range(3):

    print("\n", vms[i])

    print("CPU Allocation:",
          round(best_cpu[i], 2), "vCPU")

    print("RAM Allocation:",
          round(best_ram[i], 2), "GB")

    print("CPU Utilization:",
          round(best_cpu[i] / 8 * 100, 2), "%")

    print("RAM Utilization:",
          round(best_ram[i] / 32 * 100, 2), "%")


# -----------------------------------------
# STEP 9: DISPLAY FINAL RESULTS
# -----------------------------------------

total_cost = (
    np.sum(best_cpu * cpu_rate) +
    np.sum(best_ram * ram_rate)
)

print("\n===================================")
print("           FINAL RESULTS")
print("===================================")

print("Total CPU Allocated:",
      round(np.sum(best_cpu), 2), "vCPU")

print("Total RAM Allocated:",
      round(np.sum(best_ram), 2), "GB")

print("Total Resource Cost:",
      round(total_cost, 4))

print("Best Fitness:",
      round(best_fitness, 4))

print("\nName: Paspula Nitish Kumar")
print("USN: 1BM24CS199")
