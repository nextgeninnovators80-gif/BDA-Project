import pandas as pd
import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("===== STEP 5: MODEL EVALUATION =====")

# -----------------------------
# 1. Load Cleaned Data
# -----------------------------
df = pd.read_csv(r"C:/ETHERUM PROJECT/data/ethereum_cleaned.csv")
print("Loaded cleaned data successfully!")

# -----------------------------
# 2. CLEAN DATA EXACTLY LIKE STEP 4
# -----------------------------
df = df.drop(columns=["Unnamed: 0", "asset", "time"], errors="ignore")

# -----------------------------
# 3. Split Features & Target
# -----------------------------
X = df.drop("PriceUSD", axis=1)
y = df["PriceUSD"]

print("\nFeatures:", X.columns.tolist())
print("Target: PriceUSD")

# -----------------------------
# 4. Load Models
# -----------------------------
lr = joblib.load(r"C:/ETHERUM PROJECT/models/linear_regression.pkl")
rf = joblib.load(r"C:/ETHERUM PROJECT/models/random_forest.pkl")
scaler = joblib.load(r"C:/ETHERUM PROJECT/models/feature_scaler.pkl")

# -----------------------------
# 5. Scale ONLY for Linear Regression
# -----------------------------
X_scaled = scaler.transform(X)

# -----------------------------
# 6. Evaluation Function
# -----------------------------
def evaluate(model, X, y):
    preds = model.predict(X)
    mae = mean_absolute_error(y, preds)
    rmse = np.sqrt(mean_squared_error(y, preds))
    r2 = r2_score(y, preds)
    return mae, rmse, r2

# -----------------------------
# 7. Evaluate Both Models
# -----------------------------
lr_results = evaluate(lr, X_scaled, y)
rf_results = evaluate(rf, X, y)

print("\n===== MODEL EVALUATION RESULTS =====")

print("\nLinear Regression:")
print(f"MAE:  {lr_results[0]:.4f}")
print(f"RMSE: {lr_results[1]:.4f}")
print(f"R²:   {lr_results[2]:.4f}")

print("\nRandom Forest:")
print(f"MAE:  {rf_results[0]:.4f}")
print(f"RMSE: {rf_results[1]:.4f}")
print(f"R²:   {rf_results[2]:.4f}")
