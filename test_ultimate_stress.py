import pandas as pd
import joblib
import numpy as np
from agent_system_0 import app as agent_app
import agent_system_0

def run_ultimate_test(test_num, nom_scenario, aircraft_id, unit_id, cycle, 
                      hangar_day=3, part_day=4, law_day=10, 
                      force_component=None, force_rul=None, inject_neo4j_error=False):
    
    print(f"\n{'='*70}")
    print(f"🔥 ULTIMATE STRESS TEST {test_num} : {nom_scenario}")
    print(f"{'='*70}")
    
    # --- TEST 1 : L'ERREUR NEO4J (Coupure réseau) ---
    if inject_neo4j_error:
        print("☠️ [SYSTEM] Simulation d'une coupure réseau avec Neo4j...")
        # On modifie temporairement la fonction graph_agent pour qu'elle plante
        original_graph_agent = agent_system_0.graph_agent
        def broken_graph_agent(state):
            raise ConnectionError("Neo4j Server is offline (Connection refused).")
        agent_system_0.graph_agent = broken_graph_agent
        
    try:
        model = joblib.load('models/xgb_rul_model.joblib')
        df = pd.read_csv('data/train_FD001_processed.csv')
        capteurs_utiles = [c for c in df.columns if c.startswith('s')]
        
        sample = df[(df['unit'] == unit_id) & (df['cycle'] == cycle)][capteurs_utiles]
        
        if sample.empty:
            print("❌ [Data] Données introuvables.")
            return
            
        rul_predit = model.predict(sample)[0]
        
        # --- TEST 2 : L'ERREUR DE PRÉDICTION (RUL Négative ou Absurde) ---
        if force_rul is not None:
            rul_predit = force_rul
            print(f"☠️ [DATA] Prédiction XGBoost forcée à : {rul_predit} cycles.")
        else:
            print(f"📊 [DATA] Prédiction XGBoost normale : {rul_predit:.0f} cycles.")
            
        if rul_predit >= 50:
            print("✅ [Système] Moteur Sain. Fin du processus.")
            return
            
        print(f"🚨 [ALERTE] RUL < 50. Réveil des agents...\n")
        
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
        print(result["final_report"])
        
        # Affichage du résultat
        if "PLANIFICATION DE LA MAINTENANCE" in result["final_report"]:
            print("\n🏆 RÉSULTAT : ✅ Le système a géré la crise.")
        else:
            print("\n🏆 RÉSULTAT : ❌ Le système a bloqué l'action (Sécurité).")
            
    except Exception as e:
        print(f"\n💥 CATASTROPHE : Le système a planté ! Erreur : {e}")
        print("-> [INGÉNIEUR] Il manque un bloc 'try/except' pour gérer les pannes d'infrastructure.")
    
    finally:
        # Restauration de Neo4j si on l'a cassé
        if inject_neo4j_error:
            agent_system_0.graph_agent = original_graph_agent


if __name__ == "__main__":
    
    # TEST 1 : Coupure réseau Neo4j (Le pire cauchemar d'un système distribué)
    # Le serveur Neo4j lâche pendant que l'avion est en vol.
    run_ultimate_test(1, "Coupure Réseau Neo4j (Crash Serveur)", "N123AA", unit_id=1, cycle=192, inject_neo4j_error=True)
    
    # TEST 2 : XGBoost prédit une RUL Négative (Bug du modèle ML)
    # L'IA se trompe et dit "-5 cycles" (L'avion est déjà censé être détruit).
    run_ultimate_test(2, "Prédiction Absurde (RUL = -5)", "N123AA", unit_id=1, cycle=192, force_rul=-5)
    
    # TEST 3 : L'Ambiguïté de la pièce (Faux Ami)
    # On cherche "Bleed" au lieu de "Precooler". Le RAG va-t-il confondre ?
    run_ultimate_test(3, "Ambiguïté Sémantique ('Bleed')", "N123AA", unit_id=1, cycle=192, force_component="Bleed")
    
    # TEST 4 : Le Composant Vide (None)
    # Une erreur de base de données fait que le composant n'a pas de nom.
    run_ultimate_test(4, "Composant Vide (None)", "N123AA", unit_id=1, cycle=192, force_component=None) # On ne force pas, on laisse Neo4j décider