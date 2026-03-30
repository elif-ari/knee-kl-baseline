from pathlib import Path
import pandas as pd
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
RUNS_DIR = BASE_DIR / 'runs'

# -----------------------
# MODEL CONFIG
# -----------------------
# seçenekler: 'rf' veya 'xgb'
MODEL_TYPE = 'rf'

MODEL_PATHS = {
    'rf': RUNS_DIR / 'rf_recovery.joblib',
    'xgb': RUNS_DIR / 'xgb_recovery_synth.joblib',
}

# -----------------------
# LOAD MODEL
# -----------------------
model_path = MODEL_PATHS[MODEL_TYPE]

if not model_path.exists():
    raise FileNotFoundError(f'Model not found: {model_path}')

model = joblib.load(model_path)

print(f'✅ Using model: {MODEL_TYPE.upper()}')

# -----------------------
# RAW INPUT
# -----------------------
# Buraya backend'den veya kullanıcıdan gelen veriler gelecek.
# Şimdilik örnek veri:
raw_sample = {
    'age': 65,
    'bmi': 28,
    'diabetes': 0,
    'p_kl0': 0.0,
    'p_kl1': 0.0,
    'p_kl2': 1.0,
    'p_kl3': 0.0,
    # Model eğitiminde varsa başka alanlar da burada doldurulabilir.
}

# -----------------------
# ALIGN FEATURES
# -----------------------
if not hasattr(model, 'feature_names_in_'):
    raise AttributeError(
        'Loaded model does not expose feature_names_in_. '
        'Modeli DataFrame ile eğittiğinden emin ol.'
    )

expected_features = list(model.feature_names_in_)

sample = {}
for col in expected_features:
    sample[col] = raw_sample.get(col, 0)

df = pd.DataFrame([sample], columns=expected_features)

print('Expected features:', expected_features)
print('Input row:')
print(df)

# -----------------------
# PREDICT
# -----------------------
pred = model.predict(df)[0]

print('Predicted recovery days:', round(float(pred), 1))