# ===============================
# PREDICTIVE ANALYTICS PROJECT
# ===============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ===============================
# STEP 1: LOAD DATA
# ===============================

df = pd.read_csv("data.csv")

print("\nDataset:")
print(df)

# ===============================
# STEP 2: VISUALIZE DATA
# ===============================

plt.figure()
plt.plot(df["Year"], df["Sales"], marker='o')
plt.title("Historical Sales Data")
plt.xlabel("Year")
plt.ylabel("Sales")
plt.show()

# ===============================
# STEP 3: PREPARE DATA
# ===============================

X = df[["Year"]]
y = df["Sales"]

# ===============================
# STEP 4: TRAIN MODEL
# ===============================

model = LinearRegression()
model.fit(X, y)

# ===============================
# STEP 5: MAKE PREDICTIONS
# ===============================

y_pred = model.predict(X)

# Predict future years
future_years = pd.DataFrame({
    "Year": [2025, 2026, 2027, 2028]
})

future_pred = model.predict(future_years)

print("\nFuture Predictions:")
for year, pred in zip(future_years["Year"], future_pred):
    print(f"{year} → {pred:.2f}")

# ===============================
# STEP 6: MODEL EVALUATION
# ===============================

mae = mean_absolute_error(y, y_pred)
mse = mean_squared_error(y, y_pred)

print("\nModel Evaluation:")
print("MAE:", mae)
print("MSE:", mse)

# ===============================
# STEP 7: VISUALIZE PREDICTION
# ===============================

plt.figure()

plt.plot(df["Year"], df["Sales"], label="Actual Data", marker='o')
plt.plot(df["Year"], y_pred, label="Model Fit", linestyle="--")

# future predictions
plt.plot(future_years["Year"], future_pred, label="Future Prediction", marker='x')

plt.title("Sales Forecasting")
plt.xlabel("Year")
plt.ylabel("Sales")
plt.legend()
plt.show()

# ===============================
# FINAL MESSAGE
# ===============================

print("\n✅ Predictive Analytics Model Completed Successfully!")