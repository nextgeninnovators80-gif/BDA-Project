from fastapi import FastAPI
import joblib
import numpy as np
import pandas as pd
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Ethereum Price Prediction API",
    description="Predict ETH Price using ML models trained on Kaggle dataset.",
    version="1.0"
)

# Allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models
scaler = joblib.load("../models/feature_scaler.pkl")
lr_model = joblib.load("../models/linear_regression.pkl")
rf_model = joblib.load("../models/random_forest.pkl")

FEATURES = [
    "AdrActCnt",
    "CapMVRVCur",
    "CapMrktCurUSD",
    "HashRate",
    "NVTAdj",
    "SplyCur",
    "TxCnt",
    "TxTfrValAdjUSD",
    "VelCur1yr"
]

@app.get("/")
def home():
    return {"message": "Ethereum Prediction API is running!"}

@app.post("/predict")
def predict_price(data: dict):

    df = pd.DataFrame([data])

    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        return {"error": f"Missing features: {missing}"}

    scaled_data = scaler.transform(df[FEATURES])

    lr_pred = lr_model.predict(scaled_data)[0]
    rf_pred = rf_model.predict(df[FEATURES])[0]

    return {
        "LinearRegression_PriceUSD": float(lr_pred),
        "RandomForest_PriceUSD": float(rf_pred)
    }
