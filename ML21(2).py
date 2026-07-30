import pandas as pd
import numpy as np
import joblib
import os
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import cm

MODEL_PATH = "linear_model416.pkl"
SCALER_PATH = "scaler416.pkl"
# dataset meant to train the model for prediction
data = {
    "T": [293.15, 298.15, 303.15, 308.15, 313.15, 313.15, 313.15, 313.15, 313.15, 313.15,
          313.15, 313.15, 313.15, 318.15, 293.15, 303.15, 313.15, 313.15, 313.15, 313.15,
          313.15, 313.15, 313.15, 313.15, 313.15, 318.15, 293.15, 303.15, 313.15, 313.15,
          313.15, 313.15, 313.15, 313.15, 313.15, 313.15, 313.15, 313.15, 298.15, 298.15, 313.15, 308.15, 313.15, 313.15, 318.15, 313.15, 313.15, 315.65, 295.65, 310.65, 315.65, 313.15, 313.15, 313.15, 313.15],
    "Pco2": [20.27, 20.27, 20.27, 20.27, 20.27, 20.27, 20.27, 20.27, 20.27, 7.09,
             11.65, 15.20, 16.21, 20.27, 20.27, 20.27, 20.27, 20.27, 20.27, 20.27,
             20.27, 7.09, 11.65, 15.20, 16.21, 20.27, 20.27, 20.27, 20.27, 20.27,
             20.27, 20.27, 20.27, 7.09, 20.27, 20.27, 9.37, 13.68, 20.27, 20.27, 13.425, 20.27, 20.27, 20.27, 20.27, 20.27, 20.27, 18.24, 20.27, 20.27, 18.24, 13.68, 9.37, 15.705, 20.27],
    "mAEP": [0.25, 0.25, 0.25, 0.25, 0.05, 0.1, 0.15, 0.2, 0.25, 0.25,
             0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.05, 0.1, 0.15, 0.2,
             0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.05, 0.1,
             0.15, 0.2, 0.25, 0.25, 0.125, 0.225, 0.25, 0.25, 0.25, 0.25, 0.25, 0.15, 0.075, 0.225, 0.25, 0.125, 0.175, 0.25, 0.25, 0.15, 0.25, 0.25, 0.25, 0.25, 0.075],
    "C": [1]*14 + [2]*12 + [3]*8 + [1]*4 + [2, 3, 1, 3, 2, 3, 3]+[2]*3+[1]*3+[2]*3+[3],
    "CO2_Loading": [1.082952, 1.048958, 1.045274, 1.041575, 0.960767, 0.966722, 0.988558, 1.000468, 1.036199, 0.888398, 0.958782,
                 0.987804, 0.989307, 0.981778, 0.946084, 0.92507, 0.87541, 0.88335, 0.89129, 0.893805,
                    0.899751, 0.800226, 0.838932, 0.867737, 0.869601, 0.874118, 0.881813, 0.856362, 0.80478, 0.829066,
                    0.831018, 0.834975, 0.84289, 0.749895, 0.9876, 1.0030, 0.9355, 0.9702, 0.9425, 0.8902, 0.9685, 0.8453, 0.87938, 0.8420, 0.835598, 0.8827, 0.89255, 0.87305, 1.0582, 1.0008, 0.9890, 0.8609, 0.8245, 0.86867, 0.82477]
}
df = pd.DataFrame(data)

# transforming the data points for better fit after studying through the trend from given data 
df["T_inv"] = 1 / df["T"]
df["log_Pco2"] = np.log(df["Pco2"])
df["sqrt_mAEP"] = np.sqrt(df["mAEP"])
df = pd.get_dummies(df, columns=["C"], prefix="C")

# defining dependent and independent variables i.e. features and target 
feature_cols = ["T_inv", "log_Pco2", "sqrt_mAEP"] + [col for col in df.columns if col.startswith("C_")]
X = df[feature_cols]
y = df["CO2_Loading"]

# loading or training model depending on if model has been trained already or not 
if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
    lr_model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("Loaded saved model and scaler.")
    X_scaled = scaler.transform(X)
else:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)

    joblib.dump(lr_model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print("Model and scaler trained and saved.")

    lr_pred = lr_model.predict(X_test)
    print("\nLinear Regression Performance:")
    print(f"R² Score: {r2_score(y_test, lr_pred):.4f}")
    print(f"MSE: {mean_squared_error(y_test, lr_pred):.6f}")
    print(f"Residual Std Dev: {np.std(y_test - lr_pred):.6f}")

# input desired values to predict co2 loading 
print("\n--- Interactive Prediction Mode ---")
print("Enter values as: T Pco2 mAEP C (1/2/3)")
print("Example: 310 20 0.12 2 — or type 'quit' to exit")

while True:
    entry = input("Your input: ")
    if entry.lower() == "quit":
        print("Exiting prediction mode.")
        break
    try:
        T, P, m, C_val = map(float, entry.strip().split())
        T_inv = 1 / T
        log_P = np.log(P)
        sqrt_m = np.sqrt(m)


        C_encoded = [0, 0, 0]
        C_index = int(C_val) - 1
        if 0 <= C_index < 3:
            C_encoded[C_index] = 1
        else:
            raise ValueError("Invalid C value. Must be 1, 2, or 3.")


        new_input = pd.DataFrame([[T_inv, log_P, sqrt_m] + C_encoded], columns=feature_cols)
        new_scaled = scaler.transform(new_input)
        prediction = lr_model.predict(new_scaled)[0]

        print(f"Predicted CO₂ Loading: {prediction:.4f}")
    except Exception as e:
        print(f"Invalid input format or error: {e}")
        print("Try again using format: T Pco2 mAEP C (e.g., 310 20 0.12 2)")

    print("\nGenerating diagnostic plots...")

# Predict on the full dataset
X_scaled_full = scaler.transform(X)
y_pred_full = lr_model.predict(X_scaled_full)
residuals_full = y - y_pred_full

plt.figure(figsize=(12, 5))

# Actual vs Predicted
plt.subplot(1, 2, 1)
plt.scatter(y, y_pred_full, color="blue", alpha=0.7)
plt.plot([y.min(), y.max()], [y.min(), y.max()], "r--", lw=2)
plt.xlabel("Actual CO₂ Loading")
plt.ylabel("Predicted CO₂ Loading")
plt.title("Actual vs Predicted CO₂ Loading")

# Residuals vs Predicted
plt.subplot(1, 2, 2)
plt.scatter(y_pred_full, residuals_full, color="green", alpha=0.7)
plt.axhline(0, color="red", linestyle="--", lw=2)
plt.xlabel("Predicted CO₂ Loading")
plt.ylabel("Residuals")
plt.title("Residuals vs Predicted CO₂ Loading")

plt.tight_layout()
plt.show()
# --- Extra: Heatmap and Contour Map of CO₂ Loading vs T & Pco₂ ---

print("\nGenerating heatmap and contour maps...")

# Define ranges for T and Pco₂
T_range = np.linspace(df["T"].min(), df["T"].max(), 50)
P_range = np.linspace(df["Pco2"].min(), df["Pco2"].max(), 50)
TT, PP = np.meshgrid(T_range, P_range)

# Build grid for predictions (fix mAEP at average, C=1 for simplicity)
grid = []
for T, P in zip(np.ravel(TT), np.ravel(PP)):
    T_inv = 1/T
    log_P = np.log(P)
    sqrt_m = np.sqrt(df["mAEP"].mean())
    C_encoded = [1,0,0]  # fix solvent type (C=1)
    row = [T_inv, log_P, sqrt_m] + C_encoded
    grid.append(row)

grid_df = pd.DataFrame(grid, columns=feature_cols)
grid_scaled = scaler.transform(grid_df)
Z = lr_model.predict(grid_scaled).reshape(TT.shape)

# Contour Map
plt.figure(figsize=(8,6))
contour = plt.contourf(TT, PP, Z, cmap=cm.coolwarm, levels=20)
plt.colorbar(contour, label="Predicted CO₂ Loading")
plt.xlabel("Temperature (K)")
plt.ylabel("Pco₂ (kPa)")
plt.title("Contour Map of Predicted CO₂ Loading")
plt.show()
