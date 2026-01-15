import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error

californiaHousingData = fetch_california_housing()
X, y = californiaHousingData.data, californiaHousingData.target
housingDataFrame = pd.DataFrame(X, columns=californiaHousingData.feature_names)
housingDataFrame['price'] = y

print("Missing values:\n", housingDataFrame.isnull().sum())

# -------------------- Part (a) --------------------
print("\n======== Part (a): Training and Evaluating Default Model ========")

XTrain, XTest, yTrain, yTest = train_test_split(X, y, test_size=0.2, random_state=42)

defaultModel = GradientBoostingRegressor(random_state=42)
defaultModel.fit(XTrain, yTrain)

trainMseDefault = mean_squared_error(yTrain, defaultModel.predict(XTrain))
testMseDefault = mean_squared_error(yTest, defaultModel.predict(XTest))
print(f"Default Model Results:")
print(f"- Training MSE: {trainMseDefault:.4f}")
print(f"- Test MSE: {testMseDefault:.4f}")

# -------------------- Part (b) --------------------
print("\n======== Part (b): Hyperparameter Tuning and Evaluating Tuned Model ========")

parameterGrid = {
    'n_estimators': [100, 200],
    'learning_rate': [0.05, 0.1],
    'max_depth': [3, 5],
    'subsample': [0.8, 1.0]
}

print("\nPerforming grid search with cross-validation...")
gridSearch = GridSearchCV(
    estimator=GradientBoostingRegressor(random_state=42),
    param_grid=parameterGrid,
    scoring='neg_mean_squared_error',
    cv=3,
    verbose=1,
    return_train_score=True
)
gridSearch.fit(XTrain, yTrain)

bestParameters = gridSearch.best_params_
bestModel = gridSearch.best_estimator_

print(f"\nBest Parameters Found: {bestParameters}")
print("\nGrid Search Results Summary:")
gridSearchResults = pd.DataFrame(gridSearch.cv_results_)
gridSearchResults = gridSearchResults.sort_values(by="mean_test_score", ascending=False)
print(gridSearchResults[[
    'param_n_estimators', 'param_learning_rate', 'param_max_depth',
    'param_subsample', 'mean_test_score', 'mean_train_score'
]])

trainMseTuned = mean_squared_error(yTrain, bestModel.predict(XTrain))
testMseTuned = mean_squared_error(yTest, bestModel.predict(XTest))
print(f"\nTuned Model Results:")
print(f"- Training MSE: {trainMseTuned:.4f}")
print(f"- Test MSE: {testMseTuned:.4f}")

improvementTest = (testMseDefault - testMseTuned) / testMseDefault * 100
print("\n======== Model Comparison ========")
print(f"Default Model - Train MSE: {trainMseDefault:.4f}, Test MSE: {testMseDefault:.4f}")
print(f"Tuned Model - Train MSE: {trainMseTuned:.4f}, Test MSE: {testMseTuned:.4f}")
print(f"Test MSE Improvement: {improvementTest:.2f}%")

defaultOverfitRatio = trainMseDefault / testMseDefault
tunedOverfitRatio = trainMseTuned / testMseTuned
print("\n======== Overfitting Analysis ========")
print(f"Default Model Train/Test MSE Ratio: {defaultOverfitRatio:.4f}")
print(f"Tuned Model Train/Test MSE Ratio: {tunedOverfitRatio:.4f}")
