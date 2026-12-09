import pandas as pd
import joblib
import numpy as np
from agent_system_0 import app as agent_app

# Chargement des ressources globales
model = joblib.load('models/xgb_rul_model.joblib')
df = pd.read_csv('data/train_FD001_processed.csv')
capteurs_utiles = [c for c in df.columns if c.startswith('s')]

def run_system_test(test_num, nom_scenario, aircraft_id, unit_id, cycle, 
                    hangar_day=3, part_day=4, law_day=10, 
                    force_component=None, simulate_nan=False):
    
    print(f"\n{'='*70}")
    print(f"🚀 CAS DE TEST {test_num} : {nom_scenario}")
    print(f"{'='*70}")
    
    # ==========================================
    # ÉTAPE 1 : SILO DATA (XGBoost)
    # ==========================================
    sample = df[(df['unit'] == unit_id) & (df['cycle'] == cycle)][capteurs_utiles].copy()
    
    if sample.empty:
        print("❌ [Data] Données introuvables.")
        return
        
    if simulate_nan:
        sample.iloc[0, 0] = np.nan # On casse un capteur
        print("⚠️ [Data] Panne de capteur simulée (NaN).")
        
    rul_predit = model.predict(sample)[0]
    
    # Si on veut forcer une valeur spécifique (ex: AOG), on le fait
    if force_component == "FORCE_RUL_0":
        rul_predit = 0.0
        force_component = None # On reset
    
    print(f"📊 [Data] Prédiction RUL : {int(rul_predit)} cycles.")
    
    # ==========================================
    # ÉTAPE 2 : DÉCLENCHEMENT AUTOMATIQUE
    # ==========================================
    if rul_predit >= 50:
        print("✅ [Système] Moteur Sain. Fin du processus. (Aucun agent réveillé).")
        return
        
    print(f"🚨 [Système] ALERTE CRITIQUE (RUL < 50). Génération de BLEED_FAULT_99.")
    print("🤖 [Système] Réveil de l'architecture Multi-Agent (LangGraph)...\n")
    
    # ==========================================
    # ÉTAPE 3 & 4 : SILOS GRAPHE, LOI & LOGISTIQUE (LangGraph)
    # ==========================================
    inputs = {
        "aircraft_id": aircraft_id, 
        "fault_code": "BLEED_FAULT_99",
        "rul_days": int(rul_predit),
        "hangar_available_day": hangar_day,
        "part_arrival_day": part_day,
        "legal_deadline": law_day
    }
    
    if force_component:
        inputs["force_component"] = force_component
        
    result = agent_app.invoke(inputs)
    
    # ==========================================
    # ÉTAPE 5 : AFFICHAGE DU RÉSULTAT COMBINÉ
    # ==========================================
    rapport = result["final_report"]
    
    # On extrait juste le statut final pour faire propre
    if "✅ MAINTENANCE AUTORISÉE" in rapport and "PLANIFICATION DE LA MAINTENANCE" in rapport:
        print("🏆 RÉSULTAT : ✅ SUCCÈS TOTAL. Loi respectée et planification optimisée.")
    elif "⚠️ REVUE HUMAINE REQUISE" in rapport:
        print("🏆 RÉSULTAT : ⚠️ SUSPENDU. Revue humaine requise (Silo Loi).")
    elif "❌ MAINTENANCE NON AUTORISÉE" in rapport:
        print("🏆 RÉSULTAT : ❌ BLOQUÉ. Non conforme à la loi FAA (Silo Loi).")
    elif "❌ REJETÉ" in rapport:
        print("🏆 RÉSULTAT : ❌ BLOQUÉ. Avion non répertorié (Silo Graphe).")
    elif "❌ ÉCHEC DE PLANIFICATION" in rapport:
        print("🏆 RÉSULTAT : ❌ BLOQUÉ. Conflit physique/logistique impossible (Silo Logistique).")


if __name__ == "__main__":
    
    # 1. Avion Sain (Data OK)
    run_system_test(1, "Avion Sain (Tout va bien)", "N123AA", unit_id=1, cycle=10)
    
    # 2. Maintenance Nominale (Tous les silos sont d'accord)
    run_system_test(2, "Maintenance Standard (Loi OK, Logistique OK)", "N123AA", unit_id=1, cycle=192)
    
    # 3. Le Piège de la Négation (Silo Loi bloque le système)
    run_system_test(3, "Conflit Légal (Loi avec Négation)", "N123AA", unit_id=1, cycle=192, force_component="Precooler_Negation")
    
    # 4. L'Avion Fantôme (Silo Graphe bloque le système)
    run_system_test(4, "Avion Inconnu (Base Neo4j corrompue)", "GHOST-999", unit_id=2, cycle=280)
    
    # 5. Composant Inconnu (Silo Loi demande une revue humaine)
    run_system_test(5, "Composant Inconnu (Warp Drive)", "N123AA", unit_id=1, cycle=192, force_component="Warp_Drive")
    
    # 6. Panne de Capteur (Silo Data résiste aux NaN)
    run_system_test(6, "Panne de Capteur (NaN) mais Moteur OK", "N123AA", unit_id=1, cycle=10, simulate_nan=True)
    
    # 7. AOG Imminent (Silo Logistique bloque car RUL=0)
    run_system_test(7, "AOG (RUL = 0) - Impossible de planifier", "N123AA", unit_id=1, cycle=192, force_component="FORCE_RUL_0")
    
    # 8. Retard Logistique Extrême (Silo Logistique doit trouver J+20)
    run_system_test(8, "Retard Pièce Massive (J+20)", "N123AA", unit_id=1, cycle=192, part_day=20, law_day=30)
    
    # 9. Loi ultra-stricte (Silo Logistique échoue car la loi est plus courte que la pièce)
    run_system_test(9, "Conflit de Délais (Loi=2j, Pièce=4j)", "N123AA", unit_id=1, cycle=192, law_day=2)
    
    # 10. Composant Obsolète (Silo Graphe et Loi ne se parlent pas)
    run_system_test(10, "Avion Obsolète (Concorde)", "N123AA", unit_id=1, cycle=192, force_component="Concorde_Air_Intake")