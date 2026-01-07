# Deployment using FastAPI
from fastapi import FastAPI
import joblib
import numpy as np
from pydantic import BaseModel

app = FastAPI()

# Load model and scaler
model = joblib.load('best_model.pkl')
scaler = joblib.load('scaler.pkl')

class PredictionInput(BaseModel):
    data: list # 14 features ki list pass karni hogi

@app.get("/")
def read_root():
    return {"status": "Model API is Online"}

@app.post("/predict")
def predict(input_data: PredictionInput):
    # Data scaling and prediction
    processed_data = scaler.transform([input_data.data])
    prediction = model.predict(processed_data)
    return {"prediction": "Income >50K" if prediction[0] == 1 else "Income <=50K"}
