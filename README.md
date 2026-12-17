ridge      | 5-fold CV RMSE: 0.7205 (~$72,053)
hist_gb    | 5-fold CV RMSE: 0.4730 (~$47,299)
Test RMSE: 0.4654 (~$46,540)
Test R²:   0.8347

# Housing Price Prediction API (`ml-price-api`)

End-to-end machine learning service that predicts median California block-group housing prices using a `scikit-learn` pipeline served via `FastAPI`, validated with `Pydantic` and `Pytest`, and packaged for deployment with `Docker`.

## Project Structure
```text
ml-price-api/
├── src/
│   └── train.py          # trains, cross-validates, and saves the winning pipeline
├── app/
│   ├── __init__.py
│   ├── schemas.py        # Pydantic request/response schemas & constraints
│   └── main.py           # FastAPI /health and /predict routes
├── artifacts/
│   └── model.joblib      # serialized winning pipeline
├── tests/
│   └── test_api.py       # API smoke tests (HTTP 200 / 422)
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── README.md
```

## Dataset
Uses `scikit-learn`'s built-in California Housing dataset (`20,640` rows, `8` numeric features). The target variable is median house value expressed in units of `$100,000`.

## Model Comparison
Both pipelines were wrapped in `scikit-learn` `Pipeline` objects to prevent data leakage and compared via **5-fold cross-validation** on the 80% training split only (`random_state=42`). The winning pipeline (`HistGradientBoostingRegressor`) was refit on `X_train`, evaluated **once** on the held-out 20% test split, and saved to `artifacts/model.joblib`.

| Model | 5-Fold CV RMSE | Test RMSE | Test R² |
| :--- | :--- | :--- | :--- |
| Ridge (`StandardScaler` + `Ridge`) | 0.7205 (~$72,053) | — | — |
| HistGradientBoostingRegressor | 0.4730 (~$47,299) | 0.4654 (~$46,540) | 0.8347 |

`HistGradientBoostingRegressor` reduced 5-fold CV RMSE by **34.4%** compared to the `Ridge` baseline (`~$24,754` lower error), with test performance (`0.4654` RMSE, `0.8347` R²) closely matching cross-validation.

## API Endpoints
- **`GET /health`** — returns `{"status": "ok"}`
- **`POST /predict`** — validates 8 numeric housing features and returns the predicted median house value in `$100k` units and USD

### Example Request (`POST /predict`)
```json
{
  "MedInc": 8.3252,
  "HouseAge": 41.0,
  "AveRooms": 6.9841,
  "AveBedrms": 1.0238,
  "Population": 322.0,
  "AveOccup": 2.5556,
  "Latitude": 37.88,
  "Longitude": -122.23
}
```

### Example Response
```json
{
  "predicted_value_100k": 4.2342,
  "predicted_value_usd": 423417.61
}
```

## Run Locally (Linux / macOS / GitHub Codespaces)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install pytest httpx
python src/train.py
fastapi dev app/main.py
```
Open `/docs` (`http://127.0.0.1:8000/docs`, or via the **Ports** tab on port `8000` in Codespaces) to test interactively.

## Run Tests
```bash
python -m pytest
```
Verifies `/health` returns `200`, a valid `/predict` payload returns `200` with a positive USD prediction, and invalid input returns `422`.

## Run with Docker
```bash
docker build -t ml-price-api .
docker run -p 8000:80 ml-price-api
```
Then open `http://127.0.0.1:8000/docs` to test the containerized API.