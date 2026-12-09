from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import joblib
import pandas as pd
import sqlite3
import json
from datetime import datetime
import uvicorn

# ==========================================
# INITIALISATION
# ==========================================
app = FastAPI(title="AEROMIND-MRO API", version="1.0")

print("Chargement du modèle XGBoost...")
model = joblib.load('models/xgb_rul_model.joblib')

# Colonnes des capteurs
SENSOR_COLS = ['s2', 's3', 's4', 's7', 's8', 's9', 's11', 's12', 's13', 's14', 's15', 's17', 's20', 's21']

# ==========================================
# BASE DE DONNÉES SQLITE (Audit Trail FAA)
# ==========================================
def init_db():
    conn = sqlite3.connect('data/aeromind.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS telemetry_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            aircraft_tail TEXT,
            flight_number TEXT,
            timestamp TEXT,
            phase TEXT,
            rul_predicted REAL,
            alert_level TEXT,
            sensor_data TEXT
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS maintenance_reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            aircraft_tail TEXT,
            timestamp TEXT,
            report_text TEXT,
            status TEXT
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# ==========================================
# SCHÉMAS PYDANTIC (Contrat d'API)
# ==========================================
class TelemetryPayload(BaseModel):
    aircraft_tail: str
    flight_number: str
    timestamp: str
    phase: str  # "CLIMB", "CRUISE", "DESCENT", "GROUND"
    sensors: dict  # {"s2": 0.34, "s3": 0.45, ...}

class DiagnosticRequest(BaseModel):
    aircraft_tail: str
    hangar_available_day: int = 3
    part_arrival_day: int = 4
    legal_deadline: int = 10

# ==========================================
# ENDPOINT 1 : INGESTION ACARS
# ==========================================
@app.post("/api/telemetry")
async def receive_telemetry(payload: TelemetryPayload):
    """
    Reçoit les données ACARS d'un avion en vol.
    Prédit la RUL et la stocke dans l'audit trail.
    """
    try:
        # 1. Préparation du vecteur de capteurs
        sensor_vector = [payload.sensors.get(col, 0.5) for col in SENSOR_COLS]
        X = pd.DataFrame([sensor_vector], columns=SENSOR_COLS)
        
        # 2. Prédiction XGBoost
        rul = float(model.predict(X)[0])
        
        # 3. Détermination du niveau d'alerte
        if rul < 15:
            alert = "CRITICAL"
        elif rul < 50:
            alert = "WARNING"
        else:
            alert = "OK"
        
        # 4. Audit Trail (FAA requirement)
        conn = sqlite3.connect('data/aeromind.db')
        c = conn.cursor()
        c.execute('''
            INSERT INTO telemetry_logs 
            (aircraft_tail, flight_number, timestamp, phase, rul_predicted, alert_level, sensor_data)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (payload.aircraft_tail, payload.flight_number, payload.timestamp,
              payload.phase, rul, alert, json.dumps(payload.sensors)))
        conn.commit()
        conn.close()
        
        return {
            "aircraft_tail": payload.aircraft_tail,
            "rul": round(rul, 2),
            "alert_level": alert,
            "action_required": rul < 50,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ==========================================
# ENDPOINT 2 : FLEET STATUS
# ==========================================
@app.get("/api/fleet/status")
async def get_fleet_status():
    """
    Renvoie l'état actuel de la flotte (dernière télémétrie par avion).
    """
    conn = sqlite3.connect('data/aeromind.db')
    c = conn.cursor()
    c.execute('''
        SELECT aircraft_tail, MAX(timestamp), rul_predicted, alert_level, phase
        FROM telemetry_logs
        GROUP BY aircraft_tail
    ''')
    rows = c.fetchall()
    conn.close()
    
    fleet = []
    for row in rows:
        fleet.append({
            "aircraft_tail": row[0],
            "last_seen": row[1],
            "rul": row[2],
            "alert_level": row[3],
            "phase": row[4]
        })
    return {"fleet": fleet, "count": len(fleet)}

# ==========================================
# ENDPOINT 3 : DIAGNOSTIC COMPLET (LangGraph)
# ==========================================
@app.post("/api/diagnose")
async def run_diagnostic(req: DiagnosticRequest):
    """
    Déclenche le système multi-agent complet pour un avion.
    """
    try:
        from agent_system import app as agent_app
        
        inputs = {
            "aircraft_id": req.aircraft_tail,
            "fault_code": "BLEED_FAULT_99",
            "rul_days": 5,
            "hangar_available_day": req.hangar_available_day,
            "part_arrival_day": req.part_arrival_day,
            "legal_deadline": req.legal_deadline
        }
        
        result = agent_app.invoke(inputs)
        report = result["final_report"]
        
        # Détection du statut
        if "✅ MAINTENANCE AUTORISÉE" in report:
            status = "APPROVED"
        elif "PLAN DE CRISE" in report:
            status = "CRISIS_MODE"
        else:
            status = "REJECTED"
        
        # Sauvegarde du rapport
        conn = sqlite3.connect('data/aeromind.db')
        c = conn.cursor()
        c.execute('''
            INSERT INTO maintenance_reports (aircraft_tail, timestamp, report_text, status)
            VALUES (?, ?, ?, ?)
        ''', (req.aircraft_tail, datetime.now().isoformat(), report, status))
        conn.commit()
        conn.close()
        
        return {"aircraft_tail": req.aircraft_tail, "status": status, "report": report}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ==========================================
# ENDPOINT 4 : HISTORIQUE
# ==========================================
@app.get("/api/aircraft/{tail}/history")
async def get_history(tail: str, limit: int = 20):
    """Renvoie l'historique des dernières télémétries pour un avion."""
    conn = sqlite3.connect('data/aeromind.db')
    c = conn.cursor()
    c.execute('''
        SELECT timestamp, rul_predicted, phase 
        FROM telemetry_logs 
        WHERE aircraft_tail = ? 
        ORDER BY timestamp DESC LIMIT ?
    ''', (tail, limit))
    rows = c.fetchall()
    conn.close()
    
    return {
        "aircraft_tail": tail,
        "history": [{"timestamp": r[0], "rul": r[1], "phase": r[2]} for r in reversed(rows)]
    }

# ==========================================
# HEALTHCHECK
# ==========================================
@app.get("/")
async def health():
    return {"status": "OK", "service": "AEROMIND-MRO API", "version": "1.0"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)