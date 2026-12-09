import pandas as pd
import joblib
import numpy as np
from neo4j import GraphDatabase
from agent_system_0 import app # On importe le cerveau

# ==========================================
# 1. CHARGEMENT DES RESSOURCES
# ==========================================
print("Initialisation des ressources pour les tests avancés...")
model = joblib.load('models/xgb_rul_model.joblib')
df = pd.read_csv('data/train_FD001_processed.csv')
capteurs_utiles = [c for c in df.columns if c.startswith('s')]

# ==========================================
# 2. LES TESTS AVANCÉS
# ==========================================

def test_capteur_defaillant():
    print(f"\n{'='*60}")
    print("🔥 TEST 5 : Capteur défaillant (Robustesse ML)")
    print(f"{'='*60}")
    
    # On prend un moteur sain (Moteur 1, Cycle 1) et on casse le capteur de température s4
    corrupted_sample = df[(df['unit'] == 1) & (df['cycle'] == 1)][capteurs_utiles].copy()
    corrupted_sample['s4'] = np.nan 
    
    try:
        prediction = model.predict(corrupted_sample)[0]
        print(f"1. [Prediction IA] : Capteur s4 = NaN (Panne).")
        print(f"2. [Prediction IA] : L'IA prédit quand même : {int(prediction)} cycles.")
        print("✅ Verdict : Le modèle a survécu à la panne de capteur (XGBoost gère les NaN).")
    except Exception as e:
        print(f"❌ Le système a planté : {e}")

def test_faux_positif():
    print(f"\n{'='*60}")
    print("🔥 TEST 6 : Faux Positif (L'humain reprend le contrôle)")
    print(f"{'='*60}")
    
    print("1. [Prediction IA] : Données normales (Moteur sain).")
    print("⚠️ ALERTE FORCÉE : Le système reçoit un code défaut critique par erreur.")
    
    inputs = {
        "aircraft_id": "N123AA", 
        "fault_code": "BLEED_FAULT_99",
        "force_component": "Precooler" # On force une pièce connue
    }
    result = app.invoke(inputs)
    print("\n" + result["final_report"])

def test_effet_domino():
    print(f"\n{'='*60}")
    print("🔥 TEST 7 : Effet Domino (Intelligence du Graphe Neo4j)")
    print(f"{'='*60}")
    
    try:
        driver = GraphDatabase.driver("bolt://127.0.0.1:7690", auth=("neo4j", "Hasna123!"))
        with driver.session(database="hasna") as session:
            # On demande à Neo4j quels sont les systèmes impactés par le Bleed Air
            query = """
            MATCH (cause:System {name: "Bleed Air"})-[:AFFECTS]->(consequence:System)
            RETURN consequence.name AS impact
            """
            record = session.run(query).single()
            if record:
                print(f"-> Si le système 'Bleed Air' tombe en panne, Neo4j confirme que cela impacte : {record['impact']}")
                print("✅ Verdict : La propagation de la panne est connue du système.")
            else:
                print("❌ Aucun impact trouvé dans le graphe.")
        driver.close()
    except Exception as e:
        print(f"❌ Impossible de se connecter à Neo4j : {e}")

def test_avion_inconnu():
    print(f"\n{'='*60}")
    print("🔥 TEST 8 : Loi pour un composant obsolète (Concorde)")
    print(f"{'='*60}")
    
    inputs = {
        "aircraft_id": "N123AA", 
        "fault_code": "BLEED_FAULT_99",
        "force_component": "Concorde_Air_Intake" 
    }
    result = app.invoke(inputs)
    print("\n" + result["final_report"])

# ==========================================
# 3. EXÉCUTION DES TESTS
# ==========================================
if __name__ == "__main__":
    test_capteur_defaillant()
    test_faux_positif()
    test_effet_domino()
    test_avion_inconnu()