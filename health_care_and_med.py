
import numpy as np
import pandas as pd

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# -----------------------------------------
# STEP 1: LOAD HEART DISEASE DATASET
# -----------------------------------------
print("Loading dataset...")

heart = fetch_ucirepo(id=45)

X = heart.data.features.copy()
y = heart.data.targets.iloc[:, 0]

X = X.apply(pd.to_numeric, errors="coerce")
X = X.dropna(axis=1, how="all")
y = pd.to_numeric(y, errors="coerce")

valid = y.notna()
X = X.loc[valid].reset_index(drop=True)
y = (y.loc[valid] > 0).astype(int).reset_index(drop=True)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

feature_names = X_train.columns.tolist()
n_features = len(feature_names)


# -----------------------------------------
# STEP 2: CREATE MACHINE LEARNING MODEL
# -----------------------------------------
def create_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=2000)
    )


# -----------------------------------------
# STEP 3: FITNESS FUNCTION FOR PSO
# -----------------------------------------
def fitness(position):
    selected = position.astype(bool)

    if not selected.any():
        return 1.0

    scores = cross_val_score(
        create_model(),
        X_train.loc[:, selected],
        y_train,
        cv=3,
        scoring="accuracy"
    )

    error = 1 - scores.mean()
    penalty = 0.01 * selected.sum() / n_features

    return error + penalty


# -----------------------------------------
# STEP 4: INITIALIZE PSO
# -----------------------------------------
np.random.seed(42)

num_particles = 20
iterations = 30

positions = np.random.randint(
    0, 2, size=(num_particles, n_features)
)

velocities = np.random.uniform(
    -1, 1, size=(num_particles, n_features)
)

for i in range(num_particles):
    if positions[i].sum() == 0:
        positions[i, np.random.randint(n_features)] = 1

pbest = positions.copy()
pbest_scores = np.array([fitness(p) for p in positions])

best_index = np.argmin(pbest_scores)
gbest = pbest[best_index].copy()
gbest_score = pbest_scores[best_index]

w = 0.7
c1 = 1.5
c2 = 1.5


# -----------------------------------------
# STEP 5: RUN PSO
# -----------------------------------------
print("Running PSO feature selection...")

for iteration in range(iterations):

    for i in range(num_particles):

        r1 = np.random.random(n_features)
        r2 = np.random.random(n_features)

        velocities[i] = (
            w * velocities[i]
            + c1 * r1 * (pbest[i] - positions[i])
            + c2 * r2 * (gbest - positions[i])
        )

        probabilities = 1 / (
            1 + np.exp(-np.clip(velocities[i], -50, 50))
        )

        positions[i] = (
            np.random.random(n_features) < probabilities
        ).astype(int)

        if positions[i].sum() == 0:
            positions[i, np.random.randint(n_features)] = 1

        score = fitness(positions[i])

        if score < pbest_scores[i]:
            pbest[i] = positions[i].copy()
            pbest_scores[i] = score

        if score < gbest_score:
            gbest = positions[i].copy()
            gbest_score = score

    print(
        f"Iteration {iteration + 1}/{iterations} | "
        f"Best fitness: {gbest_score:.4f}"
    )


# -----------------------------------------
# STEP 6: TRAIN FINAL MODEL
# -----------------------------------------
selected_features = [
    feature_names[i]
    for i in range(n_features)
    if gbest[i] == 1
]

model = create_model()

model.fit(
    X_train[selected_features],
    y_train
)

test_predictions = model.predict(
    X_test[selected_features]
)

accuracy = accuracy_score(y_test, test_predictions)

print("\nModel training completed.")
print("Selected features:", selected_features)
print(f"Test accuracy: {accuracy * 100:.2f}%")


# -----------------------------------------
# STEP 7: TAKE PATIENT INPUT
# -----------------------------------------
print("\n================================")
print(" HEART DISEASE PREDICTION DEMO")
print("================================")
print("Enter numeric values for the patient.")
print("Press Enter to use the training-data median")
print("for any field you do not know.\n")

# Common clinical meanings and coding for this dataset.
# Confirm coding against the dataset documentation.
descriptions = {
    "age": "Age in years",
    "sex": "Sex (1=male, 0=female)",
    "cp": "Chest pain type (1-4)",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar >120 mg/dl (1=yes, 0=no)",
    "restecg": "Resting ECG result (0-2)",
    "thalach": "Maximum heart rate achieved",
    "exang": "Exercise-induced angina (1=yes, 0=no)",
    "oldpeak": "ST depression induced by exercise",
    "slope": "Slope of peak exercise ST segment (1-3)",
    "ca": "Major vessels colored by fluoroscopy (0-3)",
    "thal": "Thalassemia category (dataset-specific codes)"
}

patient = {}

for feature in feature_names:

    description = descriptions.get(feature, feature)

    while True:
        value = input(f"{description}: ").strip()

        if value == "":
            patient[feature] = np.nan
            break

        try:
            patient[feature] = float(value)
            break
        except ValueError:
            print("Please enter a number, or press Enter to skip.")

# Build patient record in the correct feature order
patient_df = pd.DataFrame([patient], columns=feature_names)

# Use only features selected by PSO
patient_selected = patient_df[selected_features]

# -----------------------------------------
# STEP 8: PREDICT
# -----------------------------------------
prediction = int(model.predict(patient_selected)[0])
probabilities = model.predict_proba(patient_selected)[0]

class_index = list(model.classes_).index(1)
estimated_probability = probabilities[class_index] * 100

print("\n================================")
print("             RESULT")
print("================================")

if prediction == 1:
    print("Model output: Heart disease class")
else:
    print("Model output: No heart disease class")

print(
    f"Model-estimated probability of disease class: "
    f"{estimated_probability:.2f}%"
)

print("\nThis is an educational model output,")
print("NOT a medical diagnosis or treatment recommendation.")
print("Consult a qualified healthcare professional.")
