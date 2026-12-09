import pandas as pd
import joblib
from agent_system_0 import app as agent_app

# Chargement des données NASA
model = joblib.load('models/xgb_rul_model.joblib')
df = pd.read_csv('data/train_FD001_processed.csv')
capteurs_utiles = [c for c in df.columns if c.startswith('s')]

def get_realistic_cycle(unit_id, target_rul):
    """
    Cherche un cycle où la RUL prédite est proche de target_rul.
    Cela permet d'avoir des scénarios réalistes (ex: il reste 15 jours, la pièce arrive dans 4 jours).
    """
    moteur_data = df[df['unit'] == unit_id]
    best_cycle = moteur_data['cycle'].max()
    best_diff = 9999
    
    # On teste tous les cycles pour trouver celui qui correspond le mieux à la RUL voulue
    for cycle in reversed(moteur_data['cycle'].values):
        sample = moteur_data[moteur_data['cycle'] == cycle][capteurs_utiles]
        rul = model.predict(sample)[0]
        diff = abs(rul - target_rul)
        if diff < best_diff:
            best_diff = diff
            best_cycle = cycle
        if diff <= 2: # Si on est très proche, on s'arrête
            break
    return best_cycle

def run_realistic_scenario(num, desc, aircraft_id, unit_id, target_rul, hangar, part, law):
    print(f"\n{'='*70}")
    print(f"🚀 TEST RÉEL {num}/10 : {desc}")
    print(f"Avion : {aircraft_id} | Moteur : {unit_id}")
    print(f"{'='*70}")
    
    cycle = get_realistic_cycle(unit_id, target_rul)
    sample = df[(df['unit'] == unit_id) & (df['cycle'] == cycle)][capteurs_utiles]
    
    if sample.empty:
        print("❌ [Data] Données introuvables.")
        return

    rul_predit = model.predict(sample)[0]
    print(f"📊 [XGBoost] RUL prédite : {int(rul_predit)} cycles.")
    
    if rul_predit >= 50:
        print("✅ [Système] Moteur Sain. Aucune action requise.")
        return
        
    print(f"🚨 [Système] Alerte critique. Réveil des agents...\n")
    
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
    
    # Extraction propre du résultat
    if "PLANIFICATION DE LA MAINTENANCE" in rapport:
        plan = rapport.split("PLANIFICATION DE LA MAINTENANCE")[1].split("===")[0]
        print(f"✅ SUCCÈS TOTAL (Plan trouvé) :{plan.strip()}")
    elif "ÉCHEC DE PLANIFICATION" in rapport:
        print("🛑 SÉCURITÉ : Échec de planification (Contraintes impossibles).")
    else:
        print(f"⚠️ STATUT : {rapport.split('STATUT :')[1].split('Raison')[0].strip()}")

if __name__ == "__main__":
    print("🚀 LANCEMENT DES 10 TESTS DE PRODUCTION RÉALISTES")
    
    # 1. Maintenance de routine (Moteur OK, tout est prêt)
    run_realistic_scenario(1, "Maintenance de Routine", "F-A01", 1, target_rul=15, hangar=2, part=3, law=10)
    
    # 2. Remplacement d'une Bleed Valve (Légère attente de pièce)
    run_realistic_scenario(2, "Remplacement Bleed Valve", "F-B01", 2, target_rul=20, hangar=3, part=5, law=15)
    
    # 3. Compresseur (Le cas de la recherche vectorielle)
    run_realistic_scenario(3, "Inspection Compresseur (B737)", "F-C01", 3, target_rul=12, hangar=2, part=4, law=12)
    
    # 4. Urgence AOG (Mais tout est disponible immédiatement)
    run_realistic_scenario(4, "Urgence AOG (Tout à J+1)", "F-E01", 4, target_rul=5, hangar=1, part=1, law=3)
    
    # 5. Maintenance Lourde (Immobilisation longue planifiée)
    run_realistic_scenario(5, "Maintenance Lourde (Pièce J+10)", "F-F01", 5, target_rul=25, hangar=8, part=10, law=30)
    
    # 6. APU (Attente de pièce modérée)
    run_realistic_scenario(6, "Changement APU", "F-G01", 6, target_rul=18, hangar=4, part=7, law=20)
    
    # 7. Loi Stricte (Mais possible)
    run_realistic_scenario(7, "Loi FAA Stricte (J+5)", "F-H01", 7, target_rul=14, hangar=2, part=4, law=5)
    
    # 8. Train d'atterrissage (Piece longue à venir)
    run_realistic_scenario(8, "Train d'atterrissage (Pièce J+12)", "F-I01", 8, target_rul=30, hangar=5, part=12, law=25)
    
    # 9. Air Conditioning (Standard)
    run_realistic_scenario(9, "Climatisation (ACS)", "F-J01", 9, target_rul=15, hangar=3, part=3, law=10)
    
    # 10. Le Scénario Idéal (RUL=10, Pièce J+2, Hangar J+1, Loi J+10)
    run_realistic_scenario(10, "Scénario Idéal (Tout est optimisé)", "F-A02", 10, target_rul=10, hangar=1, part=2, law=10)