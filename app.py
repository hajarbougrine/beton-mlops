from fastapi import FastAPI
import joblib
import numpy as np
from pydantic import BaseModel

app = FastAPI(title="Concrete Strength API")

model = joblib.load("models/pipeline_beton_final.pkl")

class ConcreteInput(BaseModel):
    cement: float
    blast_furnace_slag: float
    fly_ash: float
    water: float
    superplasticizer: float
    coarse_aggregate: float
    fine_aggregate: float
    age: int


@app.get("/")
def health():
    return {"status": "API running"}


@app.post("/predict")
def predict(data: ConcreteInput):
    values = np.array([[
        data.cement,
        data.blast_furnace_slag,
        data.fly_ash,
        data.water,
        data.superplasticizer,
        data.coarse_aggregate,
        data.fine_aggregate,
        data.age
    ]])

    prediction = model.predict(values)[0]

    return {
        "predicted_strength": round(float(prediction), 2)
    }
