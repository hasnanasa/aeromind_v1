import pandas as pd
import joblib
import os
from agent_system_0 import app # <--- ON IMPORTE LE CERVEAU DU SYSTEME

# --- 1. CHARGEMENT DES RESSOURCES POUR L'IA ---
print("Initialisation des ressources de test...")
model = joblib.load('models/xgb_rul_model.joblib')
df = pd.read_csv('data/train_FD001_processed.csv')
capteurs_utiles = [c for c in df.columns if c.startswith('s')]

def get_critical_cycle(unit_id):
    """Trouve un cycle où l'IA prédit une panne (< 50 cycles)"""
    moteur_data = df[df['unit'] == unit_id]
    for cycle in reversed(moteur_data['cycle'].values):
        sample = moteur_data[moteur_data['cycle'] == cycle][capteurs_utiles]
        if model.predict(sample)[0] < 50:
            return cycle
    return moteur_data['cycle'].max()

def run_scenario(nom_scenario, aircraft_id, unit_id, cycle=None, force_component=None):
    print(f"\n{'='*50}")
    print(f"🚀 TEST : {nom_scenario}")
    print(f"{'='*50}")
    
    if cycle is None:
        cycle = get_critical_cycle(unit_id)
    
    # 1. Prédiction IA locale
    sample = df[(df['unit'] == unit_id) & (df['cycle'] == cycle)][capteurs_utiles]
    rul_predit = model.predict(sample)[0]
    print(f"1. [Prediction IA] : Moteur {unit_id}, Cycle {cycle} -> RUL estimée à {int(rul_predit)} cycles.")
    
    if rul_predit >= 50:
        print("✅ Verdict : Moteur Sain. Aucune action requise.")
        return
    else:
        print("⚠️ ALERTE : Code défaut BLEED_FAULT_99 généré.")
    
    # 2. Appel du système multi-agents (Neo4j + RAG + Critic Guardrail)
    inputs = {"aircraft_id": aircraft_id, "fault_code": "BLEED_FAULT_99"}
    
    # On ajoute le composant forcé si on est dans le test "Hors la loi"
    if force_component:
        inputs["force_component"] = force_component
        
    # On lance le Cerveau (agent_system.py)
    result = app.invoke(inputs)
    
    # On affiche le rapport généré
    print("\n" + result["final_report"])

if __name__ == "__main__":
    # Scénario 1 : Sain
    run_scenario("Avion Sain", "N123AA", unit_id=1, cycle=1)
    
    # Scénario 2 : Malade (Connu)
    run_scenario("Avion Malade (Connu)", "N123AA", unit_id=1)
    
    # Scénario 3 : Fantôme (Avion inexistant)
    run_scenario("Avion Fantôme", "GHOST-999", unit_id=2)
    
    # Scénario 4 : Hors la loi (Composant introuvable)
    run_scenario("Avion Hors la Loi", "N123AA", unit_id=5, force_component="Warp_Drive_System")