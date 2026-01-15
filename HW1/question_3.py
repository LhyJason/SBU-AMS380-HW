import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# data sets
data = np.loadtxt('DataHW1.txt')
X = data[:, 1].reshape(-1, 1)
y = data[:, 0]

# Linear Regression for question (1)
model = LinearRegression().fit(X, y)
print("coefficient is", model.coef_)
print("interpret is", model.intercept_)

# Plot for question (2)
yPrediction = model.predict(X)
plt.scatter(X, y, color='orange', label='data')
plt.plot(X, yPrediction, color='blue', label='regression function')
plt.legend()
plt.show()

# X = 5 for question (4)
result = model.predict(np.array([5]).reshape(-1, 1))
print("prediction of X=5 is", result)