from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import joblib
import pandas as pd
import os

app = FastAPI(title="Breast Cancer Prediction API")

# Base Directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Static Files
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")

# Templates
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

# Load Model
model = joblib.load(os.path.join(BASE_DIR, "breast_cancer_model.pkl"))

# Load Scaler
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))

# Load Dataset
df = pd.read_csv(os.path.join(BASE_DIR, "breast_cancer_dataset.csv"))

# Feature Columns
feature_columns = df.drop(["target"], axis=1).columns.tolist()


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "features": feature_columns
        }
    )


@app.post("/predict")
async def predict(request: Request):

    form_data = await request.form()

    features = [float(form_data[col]) for col in feature_columns]

    features_scaled = scaler.transform([features])

    prediction = model.predict(features_scaled)[0]

    result = "Malignant" if prediction == "M" else "Benign"

    probability = model.predict_proba(features_scaled)[0].max() * 100

    if "text/html" in request.headers.get("accept", ""):
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "features": feature_columns,
                "prediction": f"{result} ({probability:.2f}%)"
            }
        )

    return JSONResponse(
        {
            "prediction": result,
            "confidence": f"{probability:.2f}%"
        }
    )