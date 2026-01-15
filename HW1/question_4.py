import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import scipy.stats as stats

# Data sets
data = np.loadtxt('DataHW1.txt')
X = data[:, 1].reshape(-1, 1)
y = data[:, 0]

# Linear Regression in Question 3
model = LinearRegression().fit(X, y)
yPrediction = model.predict(X)

'''The pre-process of data'''
# Number of observations
n = len(X) 
# Mean and variance of X
XMean = np.mean(X)
XVariation = np.var(X, ddof=1)


# Question (a) for confidence interval
# Calculate standard error of b1
b1SER = np.sqrt(np.sum((y - yPrediction)**2) / (n - 2)) / np.sqrt(np.sum((X - XMean)**2))

# 90% confidence interval for b1
alpha = 0.10
t_value = stats.t.ppf(1 - alpha/2, df=n-2)
lower_bound = model.coef_[0] - t_value * b1SER
upper_bound = model.coef_[0] + t_value * b1SER
print("90% Confidence interval for b1: (", lower_bound, ",", upper_bound, ")")

# Question (b) for t-test
# t statistic for b1
tStatistic = model.coef_[0] / b1SER

# p-value for the t-test
pValue = 2 * (1 - stats.t.cdf(np.abs(tStatistic), df=n-2))

print("tStatistic:", tStatistic)
print("pValue:", pValue)

# Decision rule for t-test
if pValue < alpha:
    print("Reject the null hypothesis. There is a significant linear association between X and Y. (H1)")
else:
    print("Fail to reject the null hypothesis. No significant linear association between X and Y. (H0)")

# Question (d)
# One-sided t-test for b1 > 14
givenValue = 14
tStatisticStandard = (model.coef_[0] - givenValue) / b1SER
pValueStandard = 1 - stats.t.cdf(tStatisticStandard, df=n-2)

print("tStatistic for standard test:", tStatisticStandard)
print("pValue for standard test:", pValueStandard)

# Decision rule for standard test
alphaStandard = 0.05  # Significance level for this test
if pValueStandard < alphaStandard:
    print("Reject the null hypothesis. The mean service time increase exceeds the manufacturer standard. (H1)")
else:
    print("Fail to reject the null hypothesis. The mean service time increase does not exceed the manufacturer standard. (H0)")
