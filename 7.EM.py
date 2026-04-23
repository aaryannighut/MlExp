# 7. Expectation-Maximization algorithm
import numpy as np

# Data
X = np.array([[1.0],
              [1.2],
              [1.8],
              [2.0],
              [5.0],
              [5.2],
              [5.8],
              [6.0]])

n = X.shape[0]
K = 2  # number of clusters

# Initialize parameters
np.random.seed(0)
mu = np.random.choice(X.flatten(), K).reshape(K, 1)  # Mean matrix
sigma = np.ones((K, 1))  # Variance matrix
pi = np.ones((K, 1)) / K  # Mixing coefficient matrix

# Gaussian function
def gaussian(x, mu, sigma):
    return (1/np.sqrt(2*np.pi*sigma)) * np.exp(-(x-mu)**2/(2*sigma))

# EM Iterations
for i in range(10):

    # -------- E STEP --------
    resp = np.zeros((n, K))  # Responsibility matrix

    for k in range(K):
        resp[:, k] = (pi[k] * gaussian(X, mu[k], sigma[k])).flatten()

    resp = resp / resp.sum(axis=1, keepdims=True)

    # -------- M STEP --------
    Nk = resp.sum(axis=0).reshape(K, 1)

    for k in range(K):
        mu[k] = (resp[:, k] @ X) / Nk[k]
        sigma[k] = (resp[:, k] @ ((X.flatten() - mu[k])**2)) / Nk[k]
        pi[k] = Nk[k] / n

# Output matrices
print("Responsibility Matrix (Gamma):")
print(resp)

print("\nMean Matrix (Mu):")
print(mu)

print("\nVariance Matrix (Sigma):")
print(sigma)

print("\nMixing Coefficient Matrix (Pi):")
print(pi)