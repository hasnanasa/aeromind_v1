import requests
import pandas as pd
import numpy as np
import time
import random
from datetime import datetime

# Chargement des données NASA (pour simuler de vrais capteurs)
df = pd.read_csv('data/train_FD001_processed.csv')
sensor_cols = ['s2', 's3', 's4', 's7', 's8', 's9', 's11', 's12', 's13', 's14', 's15', 's17', 's20', 's21']

# Nos 5 avions de la flotte
FLEET = [
    {"tail": "F-A01", "flight": "AF1234", "unit_id": 1},
    {"tail": "F-B01", "flight": "AF5678", "unit_id": 2},
    {"tail": "F-C01", "flight": "AF9012", "unit_id": 3},
    {"tail": "F-D01", "flight": "AF3456", "unit_id": 4},
    {"tail": "F-E01", "flight": "AF7890", "unit_id": 5},
]

def simulate_acars_stream():
    print("🚀 Démarrage du flux ACARS...")
    print("   POST vers http://localhost:8000/api/telemetry")
    print("   Ctrl+C pour arrêter\n")
    
    cycle = 180  # On commence au cycle 180 (avions proches de la panne)
    
    while True:
        for avion in FLEET:
            # Récupération des capteurs depuis les données NASA
            sample = df[(df['unit'] == avion['unit_id']) & (df['cycle'] == cycle)]
            
            if sample.empty:
                # Si le cycle n'existe pas, on prend un cycle aléatoire
                sample = df[df['unit'] == avion['unit_id']].tail(1)
            
            sensors = {col: float(sample[col].values[0]) for col in sensor_cols}
            
            # Ajout de bruit réaliste (variations en vol)
            for col in sensors:
                sensors[col] += np.random.normal(0, 0.02)
                sensors[col] = max(0, min(1, sensors[col]))
            
            payload = {
                "aircraft_tail": avion['tail'],
                "flight_number": avion['flight'],
                "timestamp": datetime.now().isoformat(),
                "phase": random.choice(["CLIMB", "CRUISE", "DESCENT"]),
                "sensors": sensors
            }
            
            try:
                r = requests.post("http://localhost:8000/api/telemetry", json=payload, timeout=30)
                if r.status_code == 200:
                    data = r.json()
                    icon = "🚨" if data["alert_level"] == "CRITICAL" else ("⚠️" if data["alert_level"] == "WARNING" else "✅")
                    print(f"{icon} {avion['tail']} | {avion['flight']} | RUL: {data['rul']:.1f} | {data['alert_level']}")
            except Exception as e:
                print(f"❌ Erreur envoi {avion['tail']}: {e}")
            
            time.sleep(0.5)  # 0.5s entre chaque avion
        
        cycle += 1
        print(f"\n--- Cycle {cycle} terminé. Prochain envoi dans 3s ---\n")
        time.sleep(3)

if __name__ == "__main__":
    simulate_acars_stream()