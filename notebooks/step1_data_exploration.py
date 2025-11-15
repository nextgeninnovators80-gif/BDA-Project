# Step 1: Data Collection & Exploration

import pandas as pd

# 1. Load dataset
df = pd.read_csv("../data/ethereum_2016_2023.csv")

# 2. Show first 10 rows
print("\n----- First 10 Rows -----\n")
print(df.head(10))

# 3. Show dataset structure
print("\n----- Dataset Info -----\n")
print(df.info())

# 4. Show summary statistics
print("\n----- Summary Statistics -----\n")
print(df.describe())

# 5. Check missing values
print("\n----- Missing Values -----\n")
print(df.isnull().sum())

# 6. Check duplicate rows
print("\n----- Duplicate Rows Count -----\n")
print(df.duplicated().sum())
