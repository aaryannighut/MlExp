#2.Study of Machine Learning Libraries and tools
import numpy as np
arr = np.array([1, 2, 3, 4, 5])
print("Array:", arr)
print("Mean:", np.mean(arr))
print("Standard Deviation:", np.std(arr))
matrix = np.array([[1, 2], [3, 4]])
print("Matrix:\n", matrix)
print("Transpose:\n", matrix.T)

import matplotlib.pyplot as plt
x = [1, 2, 3]
y = [10, 25, 30]
plt.plot(x, y, marker='o')
plt.xlabel("X-axis")
plt.ylabel("Y-axis")
plt.title("Simple Line Graph")
plt.show()

import pandas as pd
data = {
    "Age": [20, 25, 30],
    "Salary": [30000, 50000, 70000]
}
df = pd.DataFrame(data)
print(df)
print("Average Salary:", df["Salary"].mean())

from sklearn.linear_model import LinearRegression
import numpy as np
X = np.array([[1], [2], [3], [4]])
y = np.array([2, 4, 6, 8])
model = LinearRegression()
model.fit(X, y)
prediction = model.predict([[5]])
print("Prediction:", prediction)

import tensorflow as tf
import numpy as np
model = tf.keras.Sequential([
    tf.keras.Input(shape=(1,)),
    tf.keras.layers.Dense(10, activation='relu'),
    tf.keras.layers.Dense(1)
])
model.compile(optimizer='adam', loss='mse')
x = np.array([1, 2, 3, 4])
y = np.array([2, 4, 6, 8])
model.fit(x, y, epochs=100, verbose=0)
print(f"Prediction: {model.predict(np.array([[5]]))}")