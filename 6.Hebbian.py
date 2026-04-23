#6. Hebbian Learning Example (Matrix Form)
import numpy as np

# Input patterns (X)
X = np.array([
[1, -1, 1],
[-1, 1, -1],
[1, 1, -1]
])

# Target outputs (Y)
Y = np.array([
[1],
[-1],
[1]
])

print("Input Matrix X:")
print(X)

print("\nTarget Matrix Y:")
print(Y)

# Hebbian Learning Rule
# W = X^T * Y
W = np.dot(X.T, Y)

print("\nWeight Matrix W (Learned using Hebbian Learning):")
print(W)

# Testing with same input
print("\nTesting Output (X * W):")
output = np.dot(X, W)
print(output)

