import pandas as pd
import joblib
from agent_system_0 import app as agent_app

model = joblib.load('models/xgb_rul_model.joblib')
df = pd.read_csv('data/train_FD001_processed.csv')
capteurs_utiles = [c for c in df.columns if c.startswith('s')]

def get_critical_cycle(unit_id):
    """Trouve un cycle où le moteur est malade (RUL entre 10 et 20)"""
    moteur_data = df[df['unit'] == unit_id]
    for cycle in reversed(moteur_data['cycle'].values):
        sample = moteur_data[moteur_data['cycle'] == cycle][capteurs_utiles]
        rul = model.predict(sample)[0]
        # On cherche une RUL réaliste pour que la maintenance soit possible
        if 10 <= rul <= 20: 
            return cycle
    return moteur_data['cycle'].max()
def run_scenario(num, desc, tail, unit, cycle=None, hangar=3, part=4, law=10, force_comp=None, cycle_override=None):
    print(f"\n{'='*70}")
    print(f"✈️ SCÉNARIO {num:02d}/20 : {desc}")
    print(f"{'='*70}")
    
    if cycle_override is not None:
        cycle = cycle_override
    elif cycle is None:
        cycle = get_critical_cycle(unit)
        
    sample = df[(df['unit'] == unit) & (df['cycle'] == cycle)][capteurs_utiles]
    
    if sample.empty:
        print(f"❌ [Data] Moteur {unit} - Cycle {cycle} introuvable.")
        return

    rul_predit = model.predict(sample)[0]
    print(f"📊 [XGBoost] RUL : {int(rul_predit)} cycles.")
    
    if rul_predit >= 50:
        print("✅ [Système] Moteur Sain. Aucun agent réveillé.")
        return
        
    print("🚨 [Système] Alerte critique. Réveil des agents...\n")
    
    inputs = {
        "aircraft_id": tail, "fault_code": "FAULT", "rul_days": int(rul_predit),
        "hangar_available_day": hangar, "part_arrival_day": part, "legal_deadline": law
    }
    if force_comp: inputs["force_component"] = force_comp
        
    result = agent_app.invoke(inputs)
    rapport = result["final_report"]
    
    # Résumé propre
    if "PLANIFICATION DE LA MAINTENANCE" in rapport:
        print(f"✅ SUCCÈS : Plan trouvé (J+{result.get('planned_day', '?')}).")
    elif "ÉCHEC DE PLANIFICATION" in rapport:
        print("🛑 SÉCURITÉ : Échec planification (Contraintes impossibles).")
    elif "REVUE HUMAINE" in rapport:
        print("⚠️ SÉCURITÉ : Revue humaine requise.")
    else:
        print("❌ BLOQUÉ : Rejeté (Non conforme ou avion inconnu).")

if __name__ == "__main__":
    print("🚀 DÉMARRAGE DU TEST DE FLOTTE : 20 AVIONS, 20 SCÉNARIOS")
    
    # --- CATÉGORIE 1 : Le quotidien (Sains et Normaux) ---
    run_scenario(1, "Avion Sain", "F-A01", 1, cycle_override=1)
    run_scenario(2, "Avion Sain", "F-B01", 2, cycle_override=10)
    run_scenario(3, "Maintenance Standard (Precooler)", "F-A02", 3)
    run_scenario(4, "Maintenance Standard (Bleed Valve)", "F-B02", 4)
    run_scenario(5, "Maintenance Standard (Compressor)", "F-C01", 5)
    
    # --- CATÉGORIE 2 : Logistique (Retards) ---
    run_scenario(6, "Retard Pièce (J+8) mais Loi (J+10)", "F-C02", 6, part=8, law=10)
    run_scenario(7, "Retard Hangar (J+5)", "F-D01", 7, hangar=5)
    run_scenario(8, "Immobilisation Longue (J+12)", "F-D02", 8, part=12, hangar=2, law=15)
    
    # --- CATÉGORIE 3 : Lois Strictes et Conflits ---
    run_scenario(9, "Loi très stricte (J+2) vs Pièce (J+4)", "F-E01", 9, law=2, part=4)
    run_scenario(10, "Urgence AOG (RUL=1, tout à J+2)", "F-E02", 10, hangar=2, part=2, law=5)
    run_scenario(11, "Conflit Absolu (Loi J+1, Pièce J+5)", "F-F01", 11, law=1, part=5)
    
    # --- CATÉGORIE 4 : Erreurs de données et composants ---
    run_scenario(12, "Composant Inconnu (Warp Drive)", "F-F02", 12, force_comp="Warp_Drive")
    run_scenario(13, "Composant Obsolète (Concorde)", "F-G01", 13, force_comp="Concorde_Intake")
    run_scenario(14, "APU en panne", "F-G02", 14)
    run_scenario(15, "Train d'atterrissage (Landing Gear)", "F-H01", 15)
    
    # --- CATÉGORIE 5 : Avions Fantômes et Erreurs Humaines ---
    run_scenario(16, "Avion Inconnu dans Neo4j", "F-ZZZZ", 16)
    run_scenario(17, "Jours Négatifs (Erreur Humaine)", "F-H02", 17, hangar=-2, part=-1)
    run_scenario(18, "Moteur mort (RUL=0)", "F-I01", 18)
    run_scenario(19, "Alerte sur moteur sain", "F-I02", 19, cycle_override=1)
    run_scenario(20, "Le Scénario Parfait (Tout est OK)", "F-J01", 20, hangar=1, part=2, law=10)