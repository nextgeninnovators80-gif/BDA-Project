import matplotlib
matplotlib.use("Agg")  # Use non-GUI backend

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import os

# Ensure plots folder exists
os.makedirs("plots", exist_ok=True)

# Load cleaned data
df = pd.read_csv("../data/ethereum_cleaned.csv")

print("===== FEATURE ENGINEERING & CORRELATION ANALYSIS =====")

# ---------------------------
# 1. SHOW CORRELATION MATRIX
# ---------------------------
corr = df.corr(numeric_only=True)
print("\nCorrelation Matrix:\n", corr)

# -------------------------------------------------------
# 2. HIGH-QUALITY CORRELATION HEATMAP (UPPER TRIANGLE)
# -------------------------------------------------------
plt.figure(figsize=(14, 10))

mask = np.triu(np.ones_like(corr, dtype=bool))

sns.heatmap(
    corr,
    mask=mask,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    linewidths=0.5,
    cbar_kws={"shrink": 0.8},
    square=True
)

plt.title("Ethereum Feature Correlation Heatmap (Upper Triangle)", fontsize=16)
plt.tight_layout()
plt.savefig("plots/correlation_heatmap.png", dpi=300)
plt.close()
plt.show()
print("Saved: plots/correlation_heatmap.png")

# --------------------------------------------------------------------
# 3. SORTED CORRELATION WITH PRICE
# --------------------------------------------------------------------
price_corr = corr["PriceUSD"].sort_values(ascending=False)
print("\n===== Correlation of Each Feature with PriceUSD =====\n")
print(price_corr)

price_corr.to_csv("plots/price_correlations.csv")
print("Saved: plots/price_correlations.csv")

# --------------------------------------
# 4. PAIRPLOT (FAST VERSION)
# --------------------------------------
top_features = price_corr.head(4).index.tolist()  # Use only top 4 to avoid slow rendering

sns.pairplot(df[top_features], corner=True)

plt.savefig("plots/pairplot_top_features.png", dpi=300)
plt.close()    # IMPORTANT: Do not use plt.show()
print("Saved: plots/pairplot_top_features.png")

print("\n===== STEP 3 COMPLETED SUCCESSFULLY =====")