from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Initialiser l'application
app = FastAPI(title="API d'Irrigation Intelligente")

# Charger le modèle entraîné
model = joblib.load('modele_irrigation.pkl')

# Définir le format des données entrantes (Payload JSON)
class SensorData(BaseModel):
    temperature_c: float
    humidite_air_pct: float
    humidite_sol_pct: float

@app.post("/predict")
def predict_irrigation(data: SensorData):
    # Formater les données pour le modèle
    features = np.array([[data.temperature_c, data.humidite_air_pct, data.humidite_sol_pct]])
    
    # Faire la prédiction
    prediction = model.predict(features)[0]
    
    # Retourner la décision
    etat_pompe = "ON" if prediction == 1 else "OFF"
    
    return {
        "decision": etat_pompe,
        "temperature": data.temperature_c,
        "humidite_sol": data.humidite_sol_pct
    }