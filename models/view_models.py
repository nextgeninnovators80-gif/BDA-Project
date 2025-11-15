import joblib
import pandas as pd
from pprint import pprint

# Load models
lr = joblib.load("../models/linear_regression.pkl")
rf = joblib.load("../models/random_forest.pkl")
scaler = joblib.load("../models/feature_scaler.pkl")

print("\n===== LINEAR REGRESSION MODEL DETAILS =====")
print(lr)

print("\nCoefficients:")
print(lr.coef_)

print("\nIntercept:")
print(lr.intercept_)


print("\n===== RANDOM FOREST MODEL DETAILS =====")
print(rf)

print("\nFeature Importances:")
print(rf.feature_importances_)


print("\n===== SCALER DETAILS =====")
pprint(scaler.get_params())
