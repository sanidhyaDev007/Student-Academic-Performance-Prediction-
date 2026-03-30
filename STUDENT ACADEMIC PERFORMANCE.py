import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Perceptron
from sklearn.cluster import KMeans
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("data/student_data.csv")

# Select numeric columns
data = data.select_dtypes(include=['int64','float64'])

# Target column (change if needed)
X = data.drop(columns=[data.columns[-1]])
y = data[data.columns[-1]]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------
# Linear Regression
# -------------------
lr = LinearRegression()
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)

print("Linear Regression Completed")

# -------------------
# Perceptron
# -------------------
perc = Perceptron()
perc.fit(X_train, y_train > y.mean())
pred_perc = perc.predict(X_test)

print("Perceptron Accuracy:",
      accuracy_score(y_test > y.mean(), pred_perc))

# -------------------
# KMeans Clustering
# -------------------
kmeans = KMeans(n_clusters=3)
clusters = kmeans.fit_predict(X)

plt.scatter(X.iloc[:,0], X.iloc[:,1], c=clusters)
plt.title("Student Clusters")
plt.savefig("results/clusters.png")
plt.close()

# -------------------
# MLP Classifier
# -------------------
mlp = MLPClassifier(hidden_layer_sizes=(10,10), max_iter=500)
mlp.fit(X_train, y_train > y.mean())
pred_mlp = mlp.predict(X_test)

print("MLP Accuracy:",
      accuracy_score(y_test > y.mean(), pred_mlp))
