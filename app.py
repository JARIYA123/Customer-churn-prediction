from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("models/churn_model.pkl")

@app.get("/")
def home():
    return {"message": "Churn Prediction API"}

@app.post("/predict")
def predict(data: list):

    prediction = model.predict([data])

    return {"prediction": int(prediction[0])}