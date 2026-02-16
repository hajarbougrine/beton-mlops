import os
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from utils_plots import save_pred_vs_real, save_residuals, save_residuals_hist

DATA_PATH = "data/processed/concrete_processed.csv"
OUT_DIR = "artifacts"
os.makedirs(OUT_DIR, exist_ok=True)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("beton_strength_compare")

df = pd.read_csv(DATA_PATH)
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1),
    "XGBoost": XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.2, random_state=42),
}

results = []

for name, model in models.items():
    with mlflow.start_run(run_name=name):

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("model", model)
        ])

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = float(r2_score(y_test, y_pred))

        mlflow.log_param("model_name", name)
        mlflow.log_metric("RMSE", rmse)
        mlflow.log_metric("R2", r2)

        # Graphes
        pred_path = os.path.join(OUT_DIR, f"{name}_pred_vs_real.png")
        res_path = os.path.join(OUT_DIR, f"{name}_residuals.png")
        hist_path = os.path.join(OUT_DIR, f"{name}_residuals_hist.png")

        residuals = (y_test.values - y_pred)
        save_pred_vs_real(y_test.values, y_pred, pred_path)
        save_residuals(y_pred, residuals, res_path)
        save_residuals_hist(residuals, hist_path)

        mlflow.log_artifact(pred_path)
        mlflow.log_artifact(res_path)
        mlflow.log_artifact(hist_path)

        mlflow.sklearn.log_model(pipe, "model")

        results.append((name, rmse, r2))

print("\n📊 Résultats (Test):")
for n, rm, r in sorted(results, key=lambda t: t[1]):
    print(f"{n:15s}  RMSE={rm:.2f}  R2={r:.3f}")

print("\n✅ 3 modèles comparés + graphes loggés dans MLflow")
