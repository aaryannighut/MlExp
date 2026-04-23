#5.SVM Decision Boundary
# Import necessary libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.preprocessing import StandardScaler

# Load the Wine dataset
wine = load_wine()
X = wine.data[:, :2] # Using only the first two features for 2D visualization
y = wine.target

# Standardize the features (important for SVM)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# Create an SVM classifier with a linear kernel
svm = SVC(kernel="linear", C=1)
svm.fit(X_train, y_train)

# Plot the decision boundary using DecisionBoundaryDisplay
DecisionBoundaryDisplay.from_estimator(
svm,
X_train,
response_method="predict",
alpha=0.8,
cmap="coolwarm",
xlabel=wine.feature_names[0],
ylabel=wine.feature_names[1],
)

# Plot the training points
plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, s=30, edgecolors="k", cmap="coolwarm", marker='o')
plt.title("SVM Decision Boundary on Wine Dataset (First Two Features)")
plt.show()

# Print accuracy on the test set
accuracy = svm.score(X_test, y_test)
print(f"Accuracy on the test set: {accuracy * 100:.2f}%")
