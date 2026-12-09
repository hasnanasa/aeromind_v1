import numpy as np
from scipy.optimize import minimize_scalar
from ortools.sat.python import cp_model

# ==========================================
# PARAMÈTRES PHYSIQUES NON-LINÉAIRES
# ==========================================
BASE_REPAIR_COST = 10000
CASCADE_COST = 80000
DOWNTIME_PER_HOUR = 5000
CRASH_PENALTY = 500000 # Pénalité si on attend trop près de la panne

LAMBDA_DEGRADATION = 0.08
GAMMA_INFLATION = 0.15
ALPHA_CASCADE = 0.20

# ==========================================
# LES 3 LOIS NON-LINÉAIRES
# ==========================================
def repair_cost_at_time(t):
    return BASE_REPAIR_COST * np.exp(GAMMA_INFLATION * t)

def cascade_probability(t):
    return 1 - np.exp(-ALPHA_CASCADE * t)

def expected_total_cost_single(t):
    """Pour un avion seul (RUL_0 = 20h)"""
    rul_at_t = 20 * np.exp(-LAMBDA_DEGRADATION * t)
    if rul_at_t <= 0:
        return float('inf')
    
    repair = repair_cost_at_time(t)
    downtime = DOWNTIME_PER_HOUR * t
    cascade = cascade_probability(t) * CASCADE_COST
    
    # Pénalité si le moteur est presque mort
    crash_risk = max(0, (5 - rul_at_t)) * CRASH_PENALTY
    
    return repair + downtime + cascade + crash_risk

# ==========================================
# 1. OPTIMISATION POUR UN SEUL AVION (SciPy)
# ==========================================
def optimize_single_aircraft():
    print("\n" + "="*60)
    print("🎯 PARTIE 1 : Optimisation Non-Linéaire (1 Avion) - SciPy")
    print("="*60)
    
    result = minimize_scalar(
        expected_total_cost_single, 
        bounds=(0, 15), 
        method='bounded'
    )
    
    optimal_t = result.x
    optimal_cost = result.fun
    
    print(f"\n📊 Analyse de la Décision :")
    print(f"  → Temps optimal d'intervention : T+{optimal_t:.2f}h")
    print(f"  → RUL restante à ce moment : {20 * np.exp(-LAMBDA_DEGRADATION * optimal_t):.2f}h")
    print(f"  → Probabilité de cascade : {cascade_probability(optimal_t)*100:.1f}%")
    print(f"  → Coût de la réparation : ${repair_cost_at_time(optimal_t):,.0f}")
    print(f"  → COÛT TOTAL OPTIMAL : ${optimal_cost:,.0f}")
    
    print(f"\n🔬 Pourquoi T+0 est optimal ?")
    print(f"  → La fonction de coût est strictement croissante.")
    print(f"  → Chaque heure d'attente augmente l'inflation, l'immobilisation et le risque.")
    print(f"  → À T+5h, le coût est de ${expected_total_cost_single(5):,.0f} (+${expected_total_cost_single(5) - optimal_cost:,.0f})")

# ==========================================
# 2. OPTIMISATION MULTI-AVIONS (OR-Tools)
# ==========================================
def optimize_fleet_nonlinear():
    print("\n" + "="*60)
    print("🎯 PARTIE 2 : Optimisation Multi-Avions (Flotte) - OR-Tools")
    print("="*60)
    
    # 3 avions avec des dégradations DIFFÉRENTES (pour rendre les courbes uniques)
    aircrafts = [
        {"id": "Avion-A", "rul_0": 5,  "lambda": 0.20},  # RUL ultra courte, dégradation explosive
        {"id": "Avion-B", "rul_0": 15, "lambda": 0.08},  # Moyen
        {"id": "Avion-C", "rul_0": 40, "lambda": 0.02},  # RUL très longue
    ]
    def rul_for(aircraft, t):
        return aircraft["rul_0"] * np.exp(-aircraft["lambda"] * t)
    
    def cost_for(aircraft, t):
        rul = rul_for(aircraft, t)
        if rul <= 0:
            return 9999999 # Mort
        
        base_cost = repair_cost_at_time(t) + DOWNTIME_PER_HOUR * t + cascade_probability(t) * CASCADE_COST
        crash_risk = max(0, (5 - rul)) * CRASH_PENALTY
        
        return int(base_cost + crash_risk)
    
    horizon = 20
    cost_curves = []
    for a in aircrafts:
        curve = [cost_for(a, t) for t in range(horizon + 1)]
        cost_curves.append(curve)
        print(f"\n  📉 Courbe de coût pour {a['id']} (RUL={a['rul_0']}h, λ={a['lambda']}) :")
        for t in [0, 3, 6, 9, 12]:
            if t <= horizon:
                print(f"     T+{t}h : ${curve[t]:,.0f}")
    
    model = cp_model.CpModel()
    repair_time = [model.NewIntVar(0, horizon, f"t_{a['id']}") for a in aircrafts]
    
    cost_vars = []
    for i, a in enumerate(aircrafts):
        cost_var = model.NewIntVar(0, 10000000, f"cost_{a['id']}")
        model.AddElement(repair_time[i], cost_curves[i], cost_var)
        cost_vars.append(cost_var)
    
    # Contrainte du mécanicien unique (2h par réparation)
    for i in range(len(aircrafts)):
        for j in range(i + 1, len(aircrafts)):
            b = model.NewBoolVar(f"order_{i}_{j}")
            model.Add(repair_time[i] + 2 <= repair_time[j]).OnlyEnforceIf(b)
            model.Add(repair_time[j] + 2 <= repair_time[i]).OnlyEnforceIf(b.Not())
    
    model.Minimize(sum(cost_vars))
    
    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        print(f"\n\n🏆 PLAN OPTIMAL POUR LA FLOTTE")
        print("="*60)
        total = 0
        for i, a in enumerate(aircrafts):
            t = solver.Value(repair_time[i])
            cost = cost_curves[i][t]
            total += cost
            print(f"  ✈️ {a['id']} : Intervention T+{t}h | RUL restante : {rul_for(a, t):.1f}h | Coût : ${cost:,.0f}")
        print(f"\n  💰 COÛT TOTAL FLOTTE OPTIMISÉ : ${total:,.0f}")
        
                # Comparaison avec une stratégie NAÏVE (Ordre C -> B -> A : les plus sains d'abord)
        print(f"\n🔬 Comparaison avec une stratégie 'Naïve' (Ordre C -> B -> A) :")
        naive_total = 0
        t_naive = 0
        naive_order = [2, 1, 0] # Indices : C (sain), B (moyen), A (critique)
        
        for idx in naive_order:
            a = aircrafts[idx]
            cost = cost_curves[idx][t_naive]
            naive_total += cost
            print(f"  → {a['id']} réparé à T+{t_naive}h : ${cost:,.0f}")
            t_naive += 2
            
        print(f"\n  → Coût naïf total : ${naive_total:,.0f}")
        print(f"  → Économie réalisée par l'IA : ${naive_total - total:,.0f}")

# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":
    print("\n" + "🌪️"*30)
    print("   TEST NON-LINÉAIRE : DÉGRADATION EXPONENTIELLE & CASCADE")
    print("🌪️"*30)
    optimize_single_aircraft()
    optimize_fleet_nonlinear()
    print("\n" + "="*60)
    print("✅ FIN DU TEST NON-LINÉAIRE")
    print("="*60)