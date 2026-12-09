import pandas as pd
import joblib
from agent_system_0 import app as agent_app

# Chargement des données NASA
model = joblib.load('models/xgb_rul_model.joblib')
df = pd.read_csv('data/train_FD001_processed.csv')
capteurs_utiles = [c for c in df.columns if c.startswith('s')]

def get_critical_cycle(unit_id):
    """Trouve un cycle où le moteur est en fin de vie (RUL < 50)"""
    moteur_data = df[df['unit'] == unit_id]
    for cycle in reversed(moteur_data['cycle'].values):
        sample = moteur_data[moteur_data['cycle'] == cycle][capteurs_utiles]
        if model.predict(sample)[0] < 50:
            return cycle
    return moteur_data['cycle'].max()

def run_fleet_scenario(num, scenario, aircraft_id, unit_id, 
                       cycle=None, hangar=3, part=4, law=10, force_comp=None):
    print(f"\n{'='*70}")
    print(f"✈️  SCÉNARIO {num}/10 : {scenario}")
    print(f"Avion : {aircraft_id} | Moteur : {unit_id}")
    print(f"{'='*70}")
    
    if cycle is None:
        cycle = get_critical_cycle(unit_id)
        
    sample = df[(df['unit'] == unit_id) & (df['cycle'] == cycle)][capteurs_utiles]
    
    if sample.empty:
        print("❌ [Data] Données capteurs introuvables.")
        return

    rul_predit = model.predict(sample)[0]
    print(f"📊 [XGBoost] RUL prédite : {int(rul_predit)} cycles.")
    
    if rul_predit >= 50:
        print("✅ [Système] Moteur Sain. Aucun agent réveillé.")
        return
        
    print("🚨 [Système] Alerte critique. Réveil des agents...\n")
    
    inputs = {
        "aircraft_id": aircraft_id, 
        "fault_code": "BLEED_FAULT_99",
        "rul_days": int(rul_predit),
        "hangar_available_day": hangar,
        "part_arrival_day": part,
        "legal_deadline": law
    }
    
    if force_comp:
        inputs["force_component"] = force_comp
        
    result = agent_app.invoke(inputs)
    
    # On affiche juste la conclusion du rapport
    rapport = result["final_report"]
    if "PLANIFICATION DE LA MAINTENANCE" in rapport:
        plan = rapport.split("PLANIFICATION DE LA MAINTENANCE")[1].split("===")[0]
        print(f"✅ SUCCÈS (Plan trouvé) :{plan.strip()}")
    elif "ÉCHEC DE PLANIFICATION" in rapport:
        print("🛑 SÉCURITÉ : Échec de planification (Contraintes impossibles).")
    elif "REVUE HUMAINE" in rapport:
        print("⚠️ SÉCURITÉ : Revue humaine requise (Loi ambiguë ou composant inconnu).")
    else:
        print("❌ BLOQUÉ : Rejeté (Non conforme ou avion inconnu).")

if __name__ == "__main__":
    
    # 1. Avion Sain (Test de base)
    run_fleet_scenario(1, "Avion Sain", "F-AAAA", unit_id=1, cycle=1)
    
    # 2. Maintenance Standard (Precooler OK)
    run_fleet_scenario(2, "Maintenance Standard (Precooler)", "F-AAAA", unit_id=2)
    
    # 3. Maintenance sur un autre modèle (Bleed Valve)
    run_fleet_scenario(3, "Maintenance Bleed Valve (A321)", "F-BBBB", unit_id=3)
    
    # 4. Maintenance sur un Compresseur (B737)
    run_fleet_scenario(4, "Maintenance Compresseur (B737)", "F-CCCC", unit_id=4)
    
    # 5. Retard de Pièce Critique (Impossible)
    run_fleet_scenario(5, "Retard Pièce (J+15) vs Loi (J+10)", "F-DDDD", unit_id=5, part=15, law=10)
    
    # 6. Loi Ultra-Stricte (Impossible)
    run_fleet_scenario(6, "Loi Stricte (J+2) vs Hangar (J+3)", "F-EEEE", unit_id=6, law=2, hangar=3)
    
    # 7. Composant Inconnu (Warp Drive)
    run_fleet_scenario(7, "Composant Inconnu", "F-FFFF", unit_id=7, force_comp="Warp_Drive")
    
    # 8. Avion Inconnu dans la base (Ghost)
    run_fleet_scenario(8, "Avion Inconnu (Ghost)", "F-ZZZZ", unit_id=8)
    
    # 9. Avion malade mais moteur sain (Faux positif)
    run_fleet_scenario(9, "Alerte sur Moteur Sain", "F-GGGG", unit_id=9, cycle=1)
    
    # 10. Le Test Ultime : Contraintes Parfaites, tout doit fonctionner
    run_fleet_scenario(10, "Contraintes Parfaites (Succès)", "F-HHHH", unit_id=10, hangar=1, part=2, law=10)