#9. Single Layer Perceptron Learning algorithm 
import numpy as np

# XOR Dataset
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 0])

# Initialize weights and bias
weights = np.zeros(X.shape[1])
bias = 0

# Learning rate
eta = 0.1

# Number of iterations
max_iter = 1000

# Perceptron Learning Algorithm
for epoch in range(max_iter):
    # Track errors
    errors = 0

    for i in range(len(X)):
        # Linear output
        linear_output = np.dot(X[i], weights) + bias

        # Step function
        output = 1 if linear_output >= 0 else 0

        # Error calculation
        error = y[i] - output

        # Update weights and bias
        if error != 0:
            weights += eta * error * X[i]
            bias += eta * error
            errors += 1

    # Print progress
    if (epoch + 1) % 10 == 0 or errors == 0:
        print(f"Epoch {epoch + 1}/{max_iter}:")
        print(f" Weights: {weights}")
        print(f" Bias: {bias}")
        print(f" Errors in this epoch: {errors}")
        print("-" * 40)

    # Stop if converged
    if errors == 0:
        print("Converged!")
        break

# Final output
print("Training complete!")
print(f"Final Weights: {weights}")
print(f"Final Bias: {bias}")