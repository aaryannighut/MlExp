#3. To implement Linear Regression using Python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Generate random data
np.random.seed(0)
X = np.random.rand(50, 1) * 100 # Independent variable
y = 3.5 * X + 10 + np.random.randn(50, 1) * 20 # Dependent variable with noise

# Create and train the model
model = LinearRegression()
model.fit(X, y)

# Predict values
X_line = np.linspace(0, 100, 100).reshape(-1, 1)
y_line = model.predict(X_line)

# Plot data points and regression line
plt.scatter(X, y, label="Data Points")
plt.plot(X_line, y_line, label="Regression Line")
plt.xlabel("X values")
plt.ylabel("Y values")
plt.title("Linear Regression on Random Dataset")
plt.legend()
plt.grid(True)
plt.show()
