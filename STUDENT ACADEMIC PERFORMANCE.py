import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Perceptron
from sklearn.cluster import KMeans
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# ------------------------------------
# CREATE SYNTHETIC STUDENT DATASET
# ------------------------------------

np.random.seed(42)

n_students = 200

data = pd.DataFrame({
    "study_hours": np.random.randint(1, 10, n_students),
    "attendance": np.random.randint(50, 100, n_students),
    "sleep_hours": np.random.randint(4, 9, n_students),
    "previous_marks": np.random.randint(40, 95, n_students),
})

# Create realistic final score formula
data["final_score"] = (
    5 * data["study_hours"] +
    0.3 * data["attendance"] +
    0.4 * data["previous_marks"] +
    np.random.normal(0, 5, n_students)
)

print("Dataset Created Successfully\n")
print(data.head())

# ------------------------------------
# PREPARE DATA
# ------------------------------------

X = data.drop(columns=["final_score"])
y = data["final_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------
# LINEAR REGRESSION
# ------------------------------------

lr = LinearRegression()
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)

print("\nLinear Regression Model Trained")

# ------------------------------------
# PERCEPTRON CLASSIFICATION
# -------------------------------
