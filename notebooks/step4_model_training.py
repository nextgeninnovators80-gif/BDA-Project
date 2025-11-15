import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Ensure models folder exists
os.makedirs("../models", exist_ok=True)

print("===== STEP 4: MACHINE LEARNING MODEL TRAINING =====")

# -----------------------------------------------------
# 1. LOAD CLEANED DATA
# -----------------------------------------------------
df = pd.read_csv("../data/ethereum_cleaned.csv")

print("\nLoaded cleaned data successfully!")

# -----------------------------------------------------
# 2. FEATURE SELECTION
# -----------------------------------------------------

# Drop unwanted columns
df = df.drop(columns=["Unnamed: 0", "asset", "time"], errors="ignore")

# Separate features and target variable
X = df.drop(columns=["PriceUSD"])
y = df["PriceUSD"]

print("\nSelected Features:\n", X.columns.tolist())


# -----------------------------------------------------
# 3. TRAIN-TEST SPLIT
# -----------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTrain/Test Split Completed")
print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)


# -----------------------------------------------------
# 4. FEATURE SCALING
# -----------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, "../models/feature_scaler.pkl")
print("\nSaved: feature_scaler.pkl")


# -----------------------------------------------------
# 5. TRAIN MODELS
# -----------------------------------------------------

# --------- Linear Regression ----------
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)

# --------- Random Forest ----------
rf = RandomForestRegressor(
    n_estimators=300,
    random_state=42
)
rf.fit(X_train, y_train)   # RF does NOT need scaling

# -----------------------------------------------------
# 6. MODEL EVALUATION FUNCTION
# -----------------------------------------------------
def evaluate(model, X_test, y_test, scaled=False):
    if scaled:
        predictions = model.predict(X_test_scaled)
    else:
        predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    return mae, rmse, r2


# -----------------------------------------------------
# Evaluate both models
# -----------------------------------------------------

lr_mae, lr_rmse, lr_r2 = evaluate(lr, X_test, y_test, scaled=True)
rf_mae, rf_rmse, rf_r2 = evaluate(rf, X_test, y_test, scaled=False)

# Print results
print("\n===== MODEL PERFORMANCE =====")
print("\nLinear Regression:")
print(f"MAE:  {lr_mae:.4f}")
print(f"RMSE: {lr_rmse:.4f}")
print(f"R²:   {lr_r2:.4f}")

print("\nRandom Forest:")
print(f"MAE:  {rf_mae:.4f}")
print(f"RMSE: {rf_rmse:.4f}")
print(f"R²:   {rf_r2:.4f}")


# -----------------------------------------------------
# 7. SAVE MODELS
# -----------------------------------------------------
joblib.dump(lr, "../models/linear_regression.pkl")
joblib.dump(rf, "../models/random_forest.pkl")

print("\nSaved Models:")
print("→ linear_regression.pkl")
print("→ random_forest.pkl")

print("\n===== STEP 4 COMPLETED SUCCESSFULLY =====")
