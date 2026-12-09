import pandas as pd
import joblib
from agent_system_0 import app as agent_app

model = joblib.load('models/xgb_rul_model.joblib')
df = pd.read_csv('data/train_FD001_processed.csv')
capteurs_utiles = [c for c in df.columns if c.startswith('s')]

def run_dilemma_scenario(aircraft_id, unit_id, cycle, description, hangar, part, law):
    print(f"\n{'='*70}")
    print(f"⚙️ DILEMME D'INGÉNIERIE : {description}")
    print(f"{'='*70}")
    
    sample = df[(df['unit'] == unit_id) & (df['cycle'] == cycle)][capteurs_utiles]
    rul_predit = model.predict(sample)[0]
    print(f"📊 [XGBoost] RUL de l'avion {aircraft_id} : {int(rul_predit)} cycles.")
    
    if rul_predit >= 50:
        print("✅ Moteur Sain. Pas de dilemme.")
        return
        
    print("🚨 [Système] Alerte AOG. Réveil des agents...\n")
    
    inputs = {
        "aircraft_id": aircraft_id, 
        "fault_code": "BLEED_FAULT_99",
        "rul_days": int(rul_predit),
        "hangar_available_day": hangar,
        "part_arrival_day": part,
        "legal_deadline": law
    }
    
    result = agent_app.invoke(inputs)
    rapport = result["final_report"]
    
    # Extraction du résultat
    if "PLANIFICATION DE LA MAINTENANCE" in rapport:
        print(f"✅ SUCCÈS : Plan trouvé !")
        print(rapport.split("PLANIFICATION DE LA MAINTENANCE")[1].split("===")[0].strip())
    elif "ÉCHEC DE PLANIFICATION" in rapport:
        print("🛑 SÉCURITÉ : Échec. (L'avion va s'écraser avant la réparation).")
    else:
        print(f"⚠️ VALIDATION HUMAINE : {rapport.split('STATUT :')[1].split('Raison')[0].strip()}")

if __name__ == "__main__":
    print("🚀 TEST DE DILEMME D'INGÉNIERIE RÉEL")
    
    # SCÉNARIO 1 : L'attente de la pièce neuve (L'avion est cloué au sol 6 jours)
    print("\n--- PHASE 1 : On attend la pièce neuve ---")
    # Avion A : RUL très courte (2 jours), pièce neuve à J+6. 
    # Le système DOIT échouer car l'avion va mourir.
    run_dilemma_scenario(
        aircraft_id="F-A01", unit_id=1, cycle=192, 
        description="Avion A (Attente de la pièce neuve J+6)", 
        hangar=2, part=6, law=10
    )

    # SCÉNARIO 2 : La décision de Cannibaliser l'Avion B
    print("\n--- PHASE 2 : On décide de cannibaliser l'Avion B ---")
    # On dit au système que pour l'Avion A, on a la pièce à J+0 (prise sur l'Avion B)
    # Le système doit réussir et planifier la réparation immédiate.
    run_dilemma_scenario(
        aircraft_id="F-A01", unit_id=1, cycle=192, 
        description="Avion A (Après cannibalisation de F-B02)", 
        hangar=1, part=0, law=10  # Pièce dispo immédiatement
    )

    # SCÉNARIO 3 : L'Avion B est maintenant cloué au sol
    print("\n--- PHASE 3 : Conséquence sur l'Avion B ---")
    # L'Avion B n'a plus sa pièce. Il doit attendre J+6.
    # Mais l'Avion B est sain (RUL=120). Va-t-il planifier une maintenance préventive ?
    run_dilemma_scenario(
        aircraft_id="F-B02", unit_id=2, cycle=1, 
        description="Avion B (Pièce volée, en attente de la neuve J+6)", 
        hangar=1, part=6, law=10
    )

    # SCÉNARIO 4 : Cascade d'échec (Le pire cauchemar)
    print("\n--- PHASE 4 : Le pire scénario (Avion A et B en panne) ---")
    # L'Avion A est en panne (RUL=2), et l'Avion B tombe en panne en même temps (RUL=3).
    # La pièce neuve arrive à J+6. C'est la crise.
    run_dilemma_scenario(
        aircraft_id="F-B02", unit_id=2, cycle=285, # Cycle où le moteur 2 est très malade
        description="Avion B en panne (Pièce à J+6, RUL=3)", 
        hangar=1, part=6, law=10
    )