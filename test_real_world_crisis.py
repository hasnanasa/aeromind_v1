import pandas as pd
import joblib
from agent_system_0 import app as agent_app

def simulate_real_world_crisis(aircraft_id, unit_id, cycle, hangar_day, part_day, law_day):
    print(f"\n{'='*70}")
    print(f"🛫 SIMULATION DE CRISE OPÉRATIONNELLE : {aircraft_id}")
    print(f"{'='*70}")
    print(f"📍 Lieu : Aéroport secondaire (Hub distant)")
    print(f"🛠️  Logistique : Hangar disponible à J+{hangar_day} | Pièce à J+{part_day}")
    print(f"📜 Légal : La loi FAA exige une action sous {law_day} jours.")
    print(f"{'='*70}")
    
    # 1. Lecture des données capteurs
    model = joblib.load('models/xgb_rul_model.joblib')
    df = pd.read_csv('data/train_FD001_processed.csv')
    capteurs_utiles = [c for c in df.columns if c.startswith('s')]
    
    sample = df[(df['unit'] == unit_id) & (df['cycle'] == cycle)][capteurs_utiles]
    
    if sample.empty:
        print("❌ [Data] Aucune télémétrie disponible.")
        return

    # 2. Prédiction de l'IA
    rul_predit = model.predict(sample)[0]
    print(f"📊 [XGBoost] Durée de vie restante du moteur : {int(rul_predit)} jours.")
    
    # 3. Déclenchement de la crise
    print(f"\n🚨 [ALERTE] Le moteur est en fin de vie. Génération de BLEED_FAULT_99.")
    print("🤖 [MCC] Réveil des agents de maintenance...\n")
    
    inputs = {
        "aircraft_id": aircraft_id, 
        "fault_code": "BLEED_FAULT_99",
        "rul_days": int(rul_predit),
        "hangar_available_day": hangar_day,
        "part_arrival_day": part_day,
        "legal_deadline": law_day
    }
    
    # Exécution du système
    result = agent_app.invoke(inputs)
    print(result["final_report"])
    
    # 4. Analyse de la décision
    print("\n" + "="*70)
    print("📝 DÉCISION FINALE DU SYSTÈME MULTI-AGENT")
    print("="*70)
    if "Date optimale" in result["final_report"]:
        print("✅ PLAN D'ACTION : Le système a trouvé une solution viable.")
        print("   -> Action : Bloquer le hangar, acheter la pièce, et planifier l'intervention à la date calculée.")
        print("   -> Statut : L'avion pourra reprendre du service après la maintenance.")
    elif "ÉCHEC DE PLANIFICATION" in result["final_report"]:
        print("❌ PLAN D'ACTION : Aucune solution viable !")
        print("   -> Action : L'avion est cloué au sol (AOG). Il faut annuler les vols et chercher une pièce en urgence absolue (AOG Desk).")
        print("   -> Statut : CRISE MAJEURE.")
    else:
        print("⚠️ PLAN D'ACTION : En attente de validation humaine.")
        print("   -> Action : Un ingénieur doit vérifier le rapport de conformité.")

if __name__ == "__main__":
    # =================================================================
    # SCÉNARIO RÉEL 1 : La logistique est plus lente que la loi
    # =================================================================
    # Le moteur tient 8 jours. 
    # La pièce arrive à J+5. Le hangar est libre à J+2. La loi donne 10 jours.
    # Le système DOIT choisir J+5 (attendre la pièce) tout en respectant la loi.
    simulate_real_world_crisis(
        aircraft_id="N123AA",
        unit_id=1, 
        cycle=192,      # Va donner une RUL d'environ 8 jours
        hangar_day=2,   # Hangar dispo à J+2
        part_day=5,     # Pièce dispo à J+5
        law_day=10      # Loi FAA
    )
    
    print("\n\n" + "#"*70 + "\n")
    
    # =================================================================
    # SCÉNARIO RÉEL 2 : Le cauchemar (Loi vs Physique)
    # =================================================================
    # Le moteur tient 2 jours. 
    # La loi donne 10 jours.
    # Mais la pièce n'arrive qu'à J+3.
    # Le système DOIT refuser de planifier car l'avion va tomber en panne avant l'arrivée de la pièce.
    simulate_real_world_crisis(
        aircraft_id="N123AA",
        unit_id=1, 
        cycle=195,      # Va donner une RUL d'environ 2 jours
        hangar_day=1,   
        part_day=3,     
        law_day=10      
    )