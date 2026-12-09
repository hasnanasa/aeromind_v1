import pandas as pd
import numpy as np
import joblib
from agent_system_0 import app as agent_app
from ortools.sat.python import cp_model

model = joblib.load('models/xgb_rul_model.joblib')
df = pd.read_csv('data/train_FD001_processed.csv')
capteurs_utiles = [c for c in df.columns if c.startswith('s')]

def test_bruit_capteurs(unit_id, cycle):
    print(f"\n{'='*70}")
    print(f"🌪️ TEST 1 : INJECTION DE BRUIT RÉEL (Variations non-linéaires)")
    print(f"{'='*70}")
    
    sample = df[(df['unit'] == unit_id) & (df['cycle'] == cycle)][capteurs_utiles].copy()
    rul_normal = model.predict(sample)[0]
    print(f"🔮 Prédiction normale (Moteur sain) : {int(rul_normal)} cycles.")
    
    sample_bruite = sample.copy()
    for col in ['s4', 's11', 's12']:
        bruit = np.random.uniform(-0.2, 0.2, size=sample_bruite[col].shape)
        sample_bruite[col] = sample_bruite[col] + bruit
        
    rul_bruite = model.predict(sample_bruite)[0]
    print(f"🌪️ Prédiction avec bruit (Turbulences) : {int(rul_bruite)} cycles.")
    
    ecart = abs(rul_normal - rul_bruite)
    if ecart > 30:
        print(f"⚠️ ALERTE : L'IA a paniqué à cause du bruit ! Écart de {int(ecart)} cycles.")
    else:
        print(f"✅ L'IA a résisté au bruit (Écart de {int(ecart)} cycles).")

def test_optimisation_exponentielle(rul_days):
    print(f"\n{'='*70}")
    print(f"📈 TEST 2 : OPTIMISATION AVEC COÛT EXPONENTIEL (Non-linéaire)")
    print(f"{'='*70}")
    print(f"Situation : Moteur critique (RUL={rul_days}), Pièce J+5, Hangar J+2.")
    
    model_opt = cp_model.CpModel()
    d = model_opt.NewIntVar(0, 20, 'jour')
    
    # Création de la variable au carré pour OR-Tools
    d_carre = model_opt.NewIntVar(0, 400, 'd_carre')
    model_opt.AddMultiplicationEquality(d_carre, [d, d])
    
    cost_exponential = d_carre * 1000
    model_opt.Minimize(cost_exponential)
    
    model_opt.Add(d >= 5) # Pièce
    model_opt.Add(d >= 2) # Hangar
    model_opt.Add(d <= rul_days) # Moteur
    
    solver = cp_model.CpSolver()
    status = solver.Solve(model_opt)
    
    if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
        best_day = solver.Value(d)
        cost = solver.ObjectiveValue()
        print(f"✅ Le planificateur a résisté à la non-linéarité.")
        print(f"   -> Date optimale : J+{best_day} (Coût explosif : {cost} $)")
    else:
        print("❌ ÉCHEC MATHÉMATIQUE (Le solveur n'a pas trouvé de solution).")

def test_systeme_complet():
    print(f"\n{'='*70}")
    print(f"🧠 TEST 3 : CERVEAU COMPLET (Contraintes Extrêmes)")
    print(f"{'='*70}")
    
    inputs = {
        "aircraft_id": "F-A01", 
        "fault_code": "BLEED_FAULT_99",
        "rul_days": 4, 
        "hangar_available_day": 2,
        "part_arrival_day": 6, 
        "legal_deadline": 10
    }
    
    result = agent_app.invoke(inputs)
    print(result["final_report"])

if __name__ == "__main__":
    print("\n🚀 LANCEMENT DU TEST DE RÉALITÉ COMPLEXE (NON-LINÉAIRE)")
    test_bruit_capteurs(unit_id=1, cycle=50)
    test_optimisation_exponentielle(rul_days=10)
    test_systeme_complet()