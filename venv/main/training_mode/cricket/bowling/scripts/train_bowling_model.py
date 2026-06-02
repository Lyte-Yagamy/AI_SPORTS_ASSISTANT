# """
# Bowling Action Scorer — Training Script
# ========================================
# Dataset structure:
#   - 300 deliveries × 60 frames each = 18,000 rows
#   - Features: joint angles, velocities, 3-D coordinates, derived scores
#   - Target: delivery_score (0-10, one value per delivery)

# Strategy:
#   Each delivery has 60 frames. We aggregate per-delivery stats
#   (mean, std, min, max) and train a regression model on those
#   aggregated features. The live scorer replicates the same
#   aggregation over the frames captured from the camera.
# """

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

# ── 1. Load ────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(SCRIPT_DIR, "..", "data")
MODELS_DIR  = os.path.join(SCRIPT_DIR, "..", "models")

DATA_PATH  = os.path.join(DATA_DIR, "fast_bowling_synthetic_dataset.csv")
MODEL_OUT  = os.path.join(MODELS_DIR, "bowling_scorer.joblib")
SCALER_OUT = os.path.join(MODELS_DIR, "bowling_scaler.joblib")

df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} rows, {df['delivery_id'].nunique()} deliveries")

# ── 2. Feature selection ────────────────────────────────────────────────────
# Columns to drop (non-numeric or leakage)
DROP_COLS = [
    "delivery_id", "frame_index", "frame_norm",
    "quality_tier",       # derived from score → leakage
    "bowler_type",        # single-valued in this dataset
    "frame_score",        # frame-level target leaks into delivery_score
    "delivery_score",     # this IS the target
    "balance_score",      # auxiliary label, keep if you want
]

FEATURE_COLS = [c for c in df.columns if c not in DROP_COLS]
TARGET_COL   = "delivery_score"

print(f"\nFeatures used ({len(FEATURE_COLS)}):", FEATURE_COLS)

# ── 3. Aggregate per-delivery ────────────────────────────────────────────────
# Each delivery = 60 frames. Compute statistical summaries.
agg_funcs = ["mean", "std", "min", "max"]

grouped  = df.groupby("delivery_id")[FEATURE_COLS].agg(agg_funcs)
grouped.columns = ["_".join(c) for c in grouped.columns]   # flatten MultiIndex
targets  = df.groupby("delivery_id")[TARGET_COL].first()   # same score for every frame

X = grouped.values.astype(np.float32)
y = targets.values.astype(np.float32)

# Replace any NaNs (e.g. std of constant column)
X = np.nan_to_num(X, nan=0.0)

print(f"\nAggregated feature matrix: {X.shape}")
print(f"Score range: {y.min():.2f} – {y.max():.2f}  mean={y.mean():.2f}")

# Save feature names for inference
feature_names = grouped.columns.tolist()
np.save(os.path.join(MODELS_DIR, "feature_names.npy"), np.array(feature_names))

# ── 4. Train / test split ────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTrain: {len(X_train)}  |  Test: {len(X_test)}")

# ── 5. Model ─────────────────────────────────────────────────────────────────
# GradientBoosting works well for tabular regression; swap for XGBoost if available
model = Pipeline([
    ("scaler", StandardScaler()),
    ("gbr", GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        min_samples_leaf=3,
        random_state=42
    ))
])

print("\nTraining ...")
model.fit(X_train, y_train)

# ── 6. Evaluate ───────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)
mae    = mean_absolute_error(y_test, y_pred)
r2     = r2_score(y_test, y_pred)

print(f"\n-- Test-set results ----------------------------------")
print(f"  MAE : {mae:.3f}  (avg error in score points)")
print(f"  R2  : {r2:.3f}")

cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2")
print(f"  5-fold CV R2 : {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")

# ── 7. Save ───────────────────────────────────────────────────────────────────
joblib.dump(model, MODEL_OUT)
print(f"\nModel saved  -> {MODEL_OUT}")

# Save FEATURE_COLS so the live scorer can use the same set
feature_cols_path = os.path.join(MODELS_DIR, "feature_cols.txt")
with open(feature_cols_path, "w") as f:
    f.write("\n".join(FEATURE_COLS))
print(f"Feature list -> {feature_cols_path}")

# ── 8. Quick sanity check ─────────────────────────────────────────────────────
print("\n-- Sample predictions vs actual ---------------------")
for true, pred in zip(y_test[:8], y_pred[:8]):
    bar = "#" * int(pred)
    print(f"  Actual {true:.2f}  ->  Predicted {pred:.2f}  {bar}")
