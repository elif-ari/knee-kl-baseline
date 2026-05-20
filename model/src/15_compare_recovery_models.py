from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'

df = pd.read_csv(DATA_DIR / 'recovery_synth.csv')

# -----------------------
# SPLIT (CRITICAL)
# -----------------------
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

X_train = train_df.drop(columns=['recovery_days'])
y_train = train_df['recovery_days']

X_test = test_df.drop(columns=['recovery_days'])
y_test = test_df['recovery_days']

# -----------------------
# MODEL 1: XGBOOST
# -----------------------
xgb = XGBRegressor(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    random_state=42,
)

xgb.fit(X_train, y_train)
xgb_preds = xgb.predict(X_test)

# -----------------------
# MODEL 2: RANDOM FOREST
# -----------------------
rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42,
    n_jobs=-1,
)

rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

# -----------------------
# METRICS FUNCTION
# -----------------------
def evaluate(y_true, preds, name):
    mae = mean_absolute_error(y_true, preds)
    rmse = np.sqrt(mean_squared_error(y_true, preds))
    r2 = r2_score(y_true, preds)

    print(f"\n=== {name} ===")
    print('MAE:', round(mae, 2))
    print('RMSE:', round(rmse, 2))
    print('R2:', round(r2, 3))

# -----------------------
# RESULTS
# -----------------------
evaluate(y_test, xgb_preds, 'XGBoost')
evaluate(y_test, rf_preds, 'Random Forest')