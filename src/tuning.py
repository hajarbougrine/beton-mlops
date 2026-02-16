import os
import pandas as pd
import numpy as np
import joblib
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor


# ===============================
# CONFIG
# ===============================
DATA_PATH = "data/processed/concrete_processed.csv"
MODEL_OUT = "models/pipeline_beton_final.pkl"
EXPERIMENT_NAME = "beton_strength_tuning"

# ✅ cible exacte trouvée dans ton dataset
TARGET_COL = "concrete_compressive_strength"

RANDOM_STATE = 42
TEST_SIZE = 0.2


# ===============================
# MLFLOW (SQLite)
# ===============================
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment(EXPERIMENT_NAME)


# ===============================
# LOAD DATA
# ===============================
df = pd.read_csv(DATA_PATH)

# ✅ IMPORTANT : enlever les espaces cachés dans les noms de colonnes
df.columns = df.columns.str.strip()

print("Colonnes disponibles :", df.columns)

# Vérifier que la cible existe
if TARGET_COL not in df.columns:
    raise ValueError(
        f"Colonne cible '{TARGET_COL}' introuvable. "
        f"Colonnes dispo: {list(df.columns)}"
    )

X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]


# ===============================
# SPLIT
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)


# ===============================
# PIPELINE
# ===============================
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", XGBRegressor(
        objective="reg:squarederror",
        random_state=RANDOM_STATE
    ))
])


# ===============================
# GRIDSEARCH
# ===============================
param_grid = {
    "model__n_estimators": [200, 300, 400],
    "model__max_depth": [3, 4, 5],
    "model__learning_rate": [0.05, 0.1, 0.2]
}

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1,
    verbose=1
)


# ===============================
# TRAIN + LOG MLFLOW
# ===============================
os.makedirs("models", exist_ok=True)

with mlflow.start_run(run_name="XGBoost_GridSearch"):

    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    best_params = grid.best_params_

    # Eval sur test
    y_pred = best_model.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))

    # Log best params + metrics
    mlflow.log_params(best_params)
    mlflow.log_metric("RMSE", rmse)
    mlflow.log_metric("R2", r2)

    # Log model (MLflow)
    mlflow.sklearn.log_model(best_model, artifact_path="model")

    # Save local
    joblib.dump(best_model, MODEL_OUT)

print("\n✅ GRIDSEARCH TERMINÉ")
print("🏆 Best params :", best_params)
print("📊 RMSE (test) :", round(rmse, 3))
print("📈 R2 (test)   :", round(r2, 3))
print("💾 Modèle sauvegardé :", MODEL_OUT)
