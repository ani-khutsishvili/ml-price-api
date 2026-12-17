from pathlib import Path

import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"


def main():
    # 1. Load dataset (20,640 rows, 8 features; target is median house value in $100,000s)
    data = fetch_california_housing(as_frame=True)
    X = data.data
    y = data.target

    # 2. Split 80% train / 20% test (never tune on X_test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Compare a simple linear baseline vs. a nonlinear boosting model
    models = {
        "ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]),
        "hist_gb": Pipeline([
            ("model", HistGradientBoostingRegressor(random_state=42)),
        ]),
    }

    # 4. Run 5-fold cross-validation ONLY on X_train
    best_name = None
    best_rmse = float("inf")
    best_pipeline = None

    for name, pipeline in models.items():
        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=5,
            scoring="neg_root_mean_squared_error",
        )
        cv_rmse = -scores.mean()
        print(f"{name:10s} | 5-fold CV RMSE: {cv_rmse:.4f} (~${cv_rmse * 100_000:,.0f})")

        if cv_rmse < best_rmse:
            best_rmse = cv_rmse
            best_name = name
            best_pipeline = pipeline

    # 5. Fit the winner on all training data and evaluate ONCE on X_test
    best_pipeline.fit(X_train, y_train)
    preds = best_pipeline.predict(X_test)
    test_rmse = root_mean_squared_error(y_test, preds)
    test_r2 = r2_score(y_test, preds)

    print(f"\nWinner: {best_name}")
    print(f"Test RMSE: {test_rmse:.4f} (~${test_rmse * 100_000:,.0f})")
    print(f"Test R²:   {test_r2:.4f}")

    # 6. Save the entire pipeline to artifacts/model.joblib
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()