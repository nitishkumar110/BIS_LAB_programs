
import numpy as np

# Hospital resource availability
total_doctors = 10
total_nurses = 20
total_beds = 30

# Departments
departments = ["ICU", "Emergency", "General Ward"]

# Required resources (minimum requirements)
min_doctors = np.array([3, 4, 3])
min_nurses = np.array([8, 7, 5])
min_beds = np.array([10, 8, 12])

# CSA parameters
n = 10                 # Number of nests
Pa = 0.25              # Discovery probability
iterations = 100
alpha = 0.1            # Step size
lam = 1.5              # Levy flight parameter

# Fitness function
def fitness(x):
    doctors = x[0:3]
    nurses = x[3:6]
    beds = x[6:9]

    # Resource requirement penalty
    penalty = (
        np.sum(np.maximum(min_doctors - doctors, 0)) * 100 +
        np.sum(np.maximum(min_nurses - nurses, 0)) * 100 +
        np.sum(np.maximum(min_beds - beds, 0)) * 100
    )

    # Resource availability penalty
    penalty += abs(np.sum(doctors) - total_doctors) * 100
    penalty += abs(np.sum(nurses) - total_nurses) * 100
    penalty += abs(np.sum(beds) - total_beds) * 100

    # Workload imbalance
    imbalance = (
        np.std(doctors) +
        np.std(nurses) +
        np.std(beds)
    )

    return penalty + imbalance

# Generate a feasible random allocation
def generate_nest():
    doctors = np.array([3, 4, 3])
    nurses = np.array([8, 7, 5])
    beds = np.array([10, 8, 12])

    return np.concatenate([doctors, nurses, beds]).astype(float)

# Initialize nests
nests = np.array([generate_nest() for _ in range(n)])

# Lévy flight
def levy_flight():
    sigma = (
        np.math.gamma(1 + lam) *
        np.sin(np.pi * lam / 2) /
        (
            np.math.gamma((1 + lam) / 2) *
            lam * 2 ** ((lam - 1) / 2)
        )
    ) ** (1 / lam)

    u = np.random.normal(0, sigma, 9)
    v = np.random.normal(0, 1, 9)

    return u / (np.abs(v) ** (1 / lam))

# Repair solution to maintain resource constraints
def repair(x):
    x = np.maximum(np.round(x), 0).astype(int)

    for start, total, minimum in [
        (0, total_doctors, min_doctors),
        (3, total_nurses, min_nurses),
        (6, total_beds, min_beds)
    ]:
        values = x[start:start+3].copy()

        # Ensure minimum requirements
        values = np.maximum(values, minimum)

        # Adjust to match total availability
        while np.sum(values) > total:
            candidates = np.where(values > minimum)[0]
            if len(candidates) == 0:
                break
            idx = candidates[np.argmax(values[candidates] - minimum[candidates])]
            values[idx] -= 1

        while np.sum(values) < total:
            idx = np.random.randint(0, 3)
            values[idx] += 1

        x[start:start+3] = values

    return x

# Cuckoo Search
for t in range(iterations):

    for i in range(n):

        # Generate new solution using Levy flight
        new_solution = nests[i] + alpha * levy_flight()

        new_solution = repair(new_solution)

        # Select random nest
        j = np.random.randint(n)

        # Replace if new solution is better
        if fitness(new_solution) < fitness(nests[j]):
            nests[j] = new_solution

    # Abandon some nests
    for i in range(n):
        if np.random.rand() < Pa:
            nests[i] = generate_nest()

    # Keep best nest
    best_index = np.argmin([fitness(x) for x in nests])
    best_solution = nests[best_index].copy()

# Display output
print("\nBEST HOSPITAL RESOURCE ALLOCATION")
print("--------------------------------")

for i, dept in enumerate(departments):
    print(dept)
    print("Doctors:", int(best_solution[i]))
    print("Nurses:", int(best_solution[i+3]))
    print("Beds:", int(best_solution[i+6]))
    print()

print("Best Fitness:", fitness(best_solution))
