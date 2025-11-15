import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("../data/ethereum_2016_2023.csv")

print("\n===== BEFORE CLEANING =====")
print(df.info())

# -----------------------------------
# 1. Remove duplicate rows
# -----------------------------------
duplicates = df.duplicated().sum()
print(f"\nDuplicate Rows Found: {duplicates}")
df.drop_duplicates(inplace=True)

# -----------------------------------
# 2. Convert 'time' column to datetime
# -----------------------------------
if 'time' in df.columns:
    df['time'] = pd.to_datetime(df['time'], errors='coerce')

# Remove rows where time is NaT
df = df.dropna(subset=['time'])

# -----------------------------------
# 3. Remove negative or zero values
# (based on your dataset columns)
# -----------------------------------
num_columns = [
    'AdrActCnt', 'CapMVRVCur', 'CapMrktCurUSD', 'HashRate', 'NVTAdj',
    'PriceUSD', 'SplyCur', 'TxCnt', 'TxTfrValAdjUSD', 'VelCur1yr'
]

for col in num_columns:
    if col in df.columns:
        df = df[df[col] > 0]

# -----------------------------------
# 4. Handle missing values
# -----------------------------------
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Fill missing HashRate or others with forward-fill
df.fillna(method='ffill', inplace=True)

# Fill remaining numeric missing values with median
df.fillna(df.median(numeric_only=True), inplace=True)

# -----------------------------------
# 5. Re-check missing values
# -----------------------------------
print("\nMissing values after cleaning:")
print(df.isnull().sum())

# -----------------------------------
# 6. Save cleaned dataset
# -----------------------------------
output_path = "../data/ethereum_cleaned.csv"
df.to_csv(output_path, index=False)

print("\n===== CLEANING COMPLETED =====")
print(f"Cleaned dataset saved to: {output_path}")
print(df.info())
