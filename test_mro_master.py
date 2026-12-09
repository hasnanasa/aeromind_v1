import pandas as pd
import joblib
from agent_system_0 import app as agent_app

model = joblib.load('models/xgb_rul_model.joblib')
df = pd.read_csv('data/train_FD001_processed.csv')
capteurs_utiles = [c for c in df.columns if c.startswith('s')]

def get_cycle_for_rul(unit_id, target_rul):
    moteur_data = df[df['unit'] == unit_id]
    best_cycle = moteur_data['cycle'].max()
    best_diff = 9999
    for cycle in reversed(moteur_data['cycle'].values):
        sample = moteur_data[moteur_data['cycle'] == cycle][capteurs_utiles]
        rul = model.predict(sample)[0]
        diff = abs(rul - target_rul)
        if diff < best_diff:
            best_diff = diff
            best_cycle = cycle
        if diff <= 2: break
    return best_cycle

def run_mro_scenario(num, desc, aircraft_id, unit_id, target_rul, hangar, part, law, force_run=False):
    print(f"\n{'='*70}")
    print(f"🏭 SCÉNARIO MRO {num}/4 : {desc}")
    print(f"{'='*70}")
    
    cycle = get_cycle_for_rul(unit_id, target_rul)
    sample = df[(df['unit'] == unit_id) & (df['cycle'] == cycle)][capteurs_utiles]
    rul_predit = model.predict(sample)[0]
    
    print(f"📊 [XGBoost] RUL prédite : {int(rul_predit)} cycles.")
    
    # On force l'alerte si le scénario le demande (ex: Loi urgente sur avion sain)
    if rul_predit >= 50 and not force_run:
        print("✅ Moteur Sain. Aucune action requise.")
        return
    elif force_run and rul_predit >= 50:
         print("🚨 [Système] ALERTE FORCÉE (Directive FAA urgente sur avion sain).")
         rul_predit = 10 # On simule une RUL courte pour forcer la décision
    else:
         print("🚨 [Système] Alerte critique. Réveil des agents...\n")
    
    inputs = {
        "aircraft_id": aircraft_id, 
        "fault_code": "FAULT_DETECTED",
        "rul_days": int(rul_predit),
        "hangar_available_day": hangar,
        "part_arrival_day": part,
        "legal_deadline": law
    }
    
    result = agent_app.invoke(inputs)
    rapport = result["final_report"]
    
    if "PLANIFICATION DE LA MAINTENANCE" in rapport:
        plan = rapport.split("PLANIFICATION DE LA MAINTENANCE")[1].split("===")[0]
        print(f"✅ SUCCÈS : Plan trouvé !{plan.strip()}")
    elif "ÉCHEC DE PLANIFICATION" in rapport:
        print("🛑 SÉCURITÉ : Échec de planification (Contraintes impossibles).")
    else:
        print(f"⚠️ STATUT : {rapport.split('STATUT :')[1].split('Raison')[0].strip()}")

if __name__ == "__main__":
    print("🚀 LANCEMENT DES TESTS MRO DE HAUT NIVEAU")
    
    # 1. L'AVION SAIN MAIS HORS LA LOI
    # XGBoost dit que le moteur est sain (RUL=120), mais une loi FAA impose une inspection urgente.
    run_mro_scenario(1, "L'Avion Sain mais Illégal (Loi urgente)", "F-A01", 1, target_rul=120, hangar=2, part=3, law=5, force_run=True)
    
    # 2. LE DILEMME DU FRET (Standard vs Express)
    # RUL = 8 jours. Pièce Standard arrive J+10 (Echec). On simulera Express à J+3 (Succès).
    run_mro_scenario(2, "Dilemme Fret : Standard (J+10) - ÉCHEC", "F-B01", 2, target_rul=8, hangar=2, part=10, law=15)
    run_mro_scenario(2, "Dilemme Fret : Express (J+3) - SUCCÈS", "F-B01", 2, target_rul=8, hangar=2, part=3, law=15)
    
    # 3. LE PIÈGE DE LA LOI (La Loi est plus rapide que la logistique)
    # RUL = 15 jours. Hangar J+2. Pièce J+6. Loi J+5. (La pièce arrive après la loi !)
    run_mro_scenario(3, "Piège de la Loi (Loi J+5 < Pièce J+6)", "F-C01", 3, target_rul=15, hangar=2, part=6, law=5)
    
    # 4. LE CAUCHEMAR DU HANGAR
    # RUL = 10 jours. Pièce J+2. Mais le hangar est plein jusqu'à J+15 !
    run_mro_scenario(4, "Cauchemar du Hangar (Hangar J+15)", "F-D01", 4, target_rul=10, hangar=15, part=2, law=20)