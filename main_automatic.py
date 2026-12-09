import pandas as pd
import joblib
from agent_system_0 import app as agent_app

def run_automatic_pipeline(unit_id, cycle, aircraft_id):
    print(f"\n{'='*70}")
    print(f"✈️  TELEMETRIE EN DIRECT : Avion {aircraft_id} | Moteur {unit_id} | Vol n°{cycle}")
    print(f"{'='*70}")
    
    # 1. Chargement du modèle d'IA et des données capteurs (Simulation en direct)
    model = joblib.load('models/xgb_rul_model.joblib')
    df = pd.read_csv('data/train_FD001_processed.csv')
    capteurs_utiles = [c for c in df.columns if c.startswith('s')]
    
    # 2. Lecture des capteurs
    sample = df[(df['unit'] == unit_id) & (df['cycle'] == cycle)][capteurs_utiles]
    
    # 🚨 SÉCURITÉ 1 : VÉRIFICATION DE L'EXISTENCE DES DONNÉES (Doit être en premier !)
    if sample.empty:
        print("❌ [DATA AGENT] Erreur : Données introuvables pour ce moteur et ce cycle.")
        return

    # 🚨 SÉCURITÉ 2 : DATA QUALITY AGENT (Garde-fou de corruption)
    # Si la moyenne de tous les capteurs est de 0 (ou très proche de 0), c'est une panne de capteur.
    if sample.mean(axis=1).values[0] < 0.05:
        print("\n🛑 [DATA QUALITY AGENT] ERREUR CRITIQUE : Tous les capteurs sont à 0.0 !")
        print("-> Cause probable : Panne électrique ou perte de données (Data Loss).")
        print("-> Action : Clouage au sol (AOG) pour inspection manuelle du câblage. L'IA est court-circuitée par sécurité.")
        return
        
    # 3. Prédiction de l'IA (XGBoost)
    rul_predit = model.predict(sample)[0]
    print(f"📊 [XGBoost] Analyse des capteurs terminée.")
    print(f"🔮 [XGBoost] Durée de vie restante estimée : {int(rul_predit)} cycles.")
    
    # 4. DÉCLENCHEMENT AUTOMATIQUE (Le cœur du système)
    if rul_predit < 50:
        print(f"\n🚨 [ALERTE SYSTÈME] RUL < 50 cycles ! Génération du code défaut BLEED_FAULT_99.")
        print("🤖 [AUTOMATISATION] Réveil du système Multi-Agent (LangGraph)...")
        
        # On lance automatiquement les agents avec les contraintes du monde réel
        inputs = {
            "aircraft_id": aircraft_id, 
            "fault_code": "BLEED_FAULT_99",
            "rul_days": int(rul_predit),
            # Contraintes simulées du monde réel (Hangar, Pièces, Loi)
            "hangar_available_day": 3, 
            "part_arrival_day": 4, 
            "legal_deadline": 10
        }
        
        result = agent_app.invoke(inputs)
        
        print("\n" + result["final_report"])
        
    else:
        print("\n✅ [SYSTÈME] Moteur en bonne santé. Aucune action automatisée requise.")
        print("   Les agents de maintenance restent en veille.")


if __name__ == "__main__":
    # ==========================================
    # SIMULATION DE L'AUTOMATISATION 
    # ==========================================
    
    # CAS 1 : Un avion qui vient d'atterrir et qui va très bien (Moteur 1, Vol 10)
    run_automatic_pipeline(unit_id=1, cycle=10, aircraft_id="N123AA")
    
    # CAS 2 : Un avion qui vient d'atterrir avec un moteur en fin de vie (Moteur 1, Vol 192)
    run_automatic_pipeline(unit_id=1, cycle=192, aircraft_id="N123AA")
    
    # CAS 3 : Un avion qui n'existe pas dans le système mais dont le moteur est malade (Moteur 2, Vol 280)
    run_automatic_pipeline(unit_id=2, cycle=280, aircraft_id="GHOST-999")