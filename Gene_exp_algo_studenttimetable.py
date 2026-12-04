
import random

# Input
subjects = ["Maths", "Physics", "Chemistry"]
teachers = ["T1", "T2", "T3"]
slots = ["9 AM", "10 AM", "11 AM"]

population_size = 10
max_iterations = 50

# Generate random timetable
def generate_timetable():
    timetable = random.sample(subjects, len(subjects))
    return timetable

# Calculate clashes
def calculate_clashes(timetable):
    clashes = 0

    # Check teacher clashes
    for i in range(len(timetable)):
        for j in range(i + 1, len(timetable)):
            if teachers[subjects.index(timetable[i])] == \
               teachers[subjects.index(timetable[j])]:
                clashes += 1

    return clashes

# Fitness calculation
def fitness(timetable):
    clashes = calculate_clashes(timetable)
    return 1 / (1 + clashes)

# Initial population
population = [
    generate_timetable()
    for _ in range(population_size)
]

# GEA optimization
for iteration in range(max_iterations):

    # Selection
    population.sort(key=fitness, reverse=True)
    best = population[0]

    # Stop if no clashes
    if calculate_clashes(best) == 0:
        break

    new_population = [best]

    # Crossover and mutation
    while len(new_population) < population_size:

        parent1 = random.choice(population[:5])
        parent2 = random.choice(population[:5])

        child = parent1[:2] + parent2[2:]

        # Mutation
        if random.random() < 0.3:
            i, j = random.sample(range(3), 2)
            child[i], child[j] = child[j], child[i]

        # Keep each subject only once
        if sorted(child) == sorted(subjects):
            new_population.append(child)

    population = new_population

# Best timetable
best = max(population, key=fitness)

# Display output
print("\nOptimized Student Timetable")
print("--------------------------------")

for i in range(len(slots)):
    print(slots[i], ":", best[i])

print("--------------------------------")
print("Total Clashes:", calculate_clashes(best))
print("Fitness:", fitness(best))
