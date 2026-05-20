from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RUNS_DIR = BASE_DIR / "runs"

df = pd.read_csv(DATA_DIR / "recovery_synth.csv")

# TARGET
y = df["recovery_days"]

# FEATURES
X = df.drop(columns=["recovery_days"])

# MODEL
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X, y)

# PREDICT
preds = model.predict(X)

mae = mean_absolute_error(y, preds)
rmse = mean_squared_error(y, preds) ** 0.5
r2 = r2_score(y, preds)

print("=== Random Forest Recovery ===")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2:", round(r2, 3))

# SAVE
save_path = RUNS_DIR / "rf_recovery.joblib"
joblib.dump(model, save_path)

print("✅ saved:", save_path)