#4.To study and Implement Logistic Regression
# Import required libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
# Study hours (independent variable)
X = np.array([1,2,3,4,5,6,7,8,9,10]).reshape(-1,1)

# Result (0 = Fail, 1 = Pass)
y = np.array([0,0,0,0,1,1,1,1,1,1])

# Create Logistic Regression model
model = LogisticRegression()

# Train the model
model.fit(X, y)

# Predict result for new data
study_hours = np.array([[3.5]])
prediction = model.predict(study_hours)

print("Prediction for 3.5 study hours:", "Pass" if prediction[0] == 1 else "Fail")

# Plot data points
plt.scatter(X, y, color='blue', label='Actual Data')

# Plot logistic regression curve
X_test = np.linspace(0, 8, 100).reshape(-1, 1)
y_prob = model.predict_proba(X_test)[:, 1]
plt.plot(X_test, y_prob, color='red', label='Logistic Curve')

plt.xlabel("Study Hours")
plt.ylabel("Probability of Passing")
plt.title("Logistic Regression – Study Hours vs Result")
plt.legend()
plt.show()
