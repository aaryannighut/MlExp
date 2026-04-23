# 8. McCulloch Pitts Model
import numpy as np

# Define McCulloch-Pitts Model
def mcculloch_pitts(inputs):
    # Weights for AND gate (Threshold = 1)
    weights = np.array([1, 1])
    bias = -1  # Bias for AND gate

    # Compute the sum of inputs * weights + bias
    summation = np.dot(inputs, weights) + bias

    # Apply step function
    output = np.where(summation >= 0, 1, 0)

    return output

# AND gate inputs
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])

# Get McCulloch-Pitts model output for AND gate
y = mcculloch_pitts(X)

# Display the output matrix
print("Input Matrix (X):")
print(X)

print("\nOutput Matrix (y):")
print(y)