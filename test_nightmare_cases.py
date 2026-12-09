import pandas as pd
import joblib
import numpy as np
from agent_system_0 import app as agent_app

model = joblib.load('models/xgb_rul_model.joblib')
df = pd.read_csv('data/train_FD001_processed.csv')
capteurs_utiles = [c for c in df.columns if c.startswith('s')]

def run_nightmare_test(test_num, nom_scenario, aircraft_id, unit_id, cycle, 
                       hangar_day=3, part_day=4, law_day=10, 
                       force_component=None, corrupt_sensors=False):
    
    print(f"\n{'='*70}")
    print(f"☠️ NIGHTMARE TEST {test_num} : {nom_scenario}")
    print(f"{'='*70}")
    
    # ÉTAPE 1 : Data (XGBoost)
    sample = df[(df['unit'] == unit_id) & (df['cycle'] == cycle)][capteurs_utiles].copy()
    
    if corrupt_sensors:
        # On met TOUS les capteurs à 0 (données totalement corrompues)
        sample.iloc[0, :] = 0.0 
        print("☠️ [Data] Corruption totale : Tous les capteurs sont à 0.0")
    if sample.mean(axis=1).values[0] < 0.05:
        print("🛑 [DATA QUALITY AGENT] ERREUR CRITIQUE : Tous les capteurs sont à 0.0 !")
        print("-> Action : Clouage au sol (AOG) par sécurité. L'IA est court-circuitée.")
        return

    rul_predit = model.predict(sample)[0]
    rul_predit = model.predict(sample)[0]
    print(f"📊 [Data] Prédiction RUL : {int(rul_predit)} cycles.")
    
    if rul_predit >= 50:
        print("✅ [Système] Moteur Sain. Le système ignore la corruption.")
        return
        
    print(f"🚨 [Système] ALERTE CRITIQUE. Réveil des agents...\n")
    
    # ÉTAPE 2, 3, 4 : Graphe, Loi, Logistique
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
        
    try:
        result = agent_app.invoke(inputs)
        rapport = result["final_report"]
        
        # Extraction du statut final
        if "✅ MAINTENANCE AUTORISÉE" in rapport and "PLANIFICATION DE LA MAINTENANCE" in rapport:
            print("🏆 RÉSULTAT : ✅ SUCCÈS. Le système a géré la crise.")
        elif "⚠️ REVUE HUMAINE REQUISE" in rapport:
            print("🏆 RÉSULTAT : ⚠️ SUSPENDU. L'humain reprend le contrôle (Sécurité).")
        elif "❌ MAINTENANCE NON AUTORISÉE" in rapport:
            print("🏆 RÉSULTAT : ❌ BLOQUÉ. Non conforme (Sécurité Loi).")
        elif "❌ REJETÉ" in rapport:
            print("🏆 RÉSULTAT : ❌ BLOQUÉ. Avion inconnu (Sécurité Graphe).")
        elif "❌ ÉCHEC DE PLANIFICATION" in rapport:
            print("🏆 RÉSULTAT : ❌ BLOQUÉ. Conflit mathématique (Sécurité Logistique).")
            
    except Exception as e:
        print(f"💥 CATASTROPHE : Le système a PLANTÉ avec l'erreur : {e}")


if __name__ == "__main__":
    
    # 1. LA PANNE FANTÔME (Tous les capteurs sont à 0)
    # Le pire cauchemar : un bug informatique envoie des données vides.
    run_nightmare_test(1, "Corruption Totale des Capteurs (0.0)", "N123AA", unit_id=1, cycle=192, corrupt_sensors=True)
    
    # 2. L'AVION INCONNU AVEC UNE PANNE MORTELLE
    # L'avion n'est pas dans Neo4j, mais le moteur est en feu.
    run_nightmare_test(2, "Avion Fantôme en Flammes", "BOEING-747-UNKNOWN", unit_id=1, cycle=192)
    
    # 3. LE PARADOXE MATHÉMATIQUE (Jours Négatifs)
    # Un utilisateur entre des contraintes impossibles : la pièce arrive dans -10 jours.
    run_nightmare_test(3, "Paradoxe Temporel (Jours Négatifs)", "N123AA", unit_id=1, cycle=192, part_day=-10)
    
    # 4. LA LOI INCOMPRÉHENSIBLE (Composant avec des caractères bizarres)
    # On force un composant qui n'a aucun sens pour voir si le dictionnaire survit.
    run_nightmare_test(4, "Injection de Caractères Spéciaux", "N123AA", unit_id=1, cycle=192, force_component="@#$%^&*()_+")
    
    # 5. LE CONFLIT ABSOLU (La loi est plus rapide que la physique)
    # La loi exige une réparation au Jour 1, mais la pièce n'arrive qu'au Jour 5 et le moteur meurt au Jour 2.
    run_nightmare_test(5, "Conflit Absolu (Loi=1j, Pièce=5j, RUL=2j)", "N123AA", unit_id=1, cycle=192, law_day=1, part_day=5)
    
    # 6. L'ÉCHELLE DE COÛT EXTRÊME (Attente de 100 jours)
    # Le moteur tient 120 jours, la pièce arrive dans 100 jours. Le planificateur doit-il exploser à cause du coût ?
    run_nightmare_test(6, "Immobilisation Extrême (100 Jours)", "N123AA", unit_id=1, cycle=50, part_day=100, law_day=150)