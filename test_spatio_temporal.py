from ortools.sat.python import cp_model

def test_spatio_temporal_fixed():
    print(f"\n{'='*70}")
    print(f"🌍 TEST ULTIME : ROUTAGE SPATIO-TEMPORIEL (Version Corrigée)")
    print(f"{'='*70}")
    
    villes = ["Paris", "Casablanca", "Marrakech"]
    deadlines = [6, 8, 10] # RUL
    travel_times = [
        [0, 3, 4],  # Depuis Paris
        [3, 0, 2],  # Depuis Casablanca
        [4, 2, 0]   # Depuis Marrakech
    ]
    
    REPAIR_TIME = 2
    HORIZON = 30
    N = 3

    model = cp_model.CpModel()

    # --- VARIABLES TEMPORELLES ---
    arrival = [model.NewIntVar(0, HORIZON, f'arrival_{i}') for i in range(N)]
    repaired = [model.NewBoolVar(f'repaired_{i}') for i in range(N)]

    # Le mécanicien démarre à Paris (Ville 0) à T=0
    start_time = 0

    # --- VARIABLES DE ROUTAGE (LE COEUR DU PROBLÈME) ---
    arcs = {}
    for i in range(N):
        for j in range(N):
            if i != j:
                arcs[(i, j)] = model.NewBoolVar(f'arc_{i}_{j}')

    # 🚨 LA CORRECTION EST ICI : On utilise AddCircuit avec TOUS les arcs
    # Cela force une boucle parfaite (ex: Paris -> Casa -> Marrakech -> Paris)
    all_arcs = [(i, j, arcs[(i, j)]) for i in range(N) for j in range(N) if i != j]
    model.AddCircuit(all_arcs)

    # --- LIER LE TEMPS AUX DÉPLACEMENTS ---
    M = 100 # Grande constante pour Big-M
    for i in range(N):
        for j in range(N):
            if i != j:
                if i == 0:
                    # Si on part de Paris, on ajoute le temps de réparation initial
                    model.Add(arrival[j] >= start_time + REPAIR_TIME + travel_times[i][j]).OnlyEnforceIf(arcs[(i, j)])
                else:
                    # Si on est ailleurs, on ajoute le temps de vol au temps d'arrivée précédent
                    model.Add(arrival[j] >= arrival[i] + REPAIR_TIME + travel_times[i][j] - M * (1 - arcs[(i, j)]))

    # --- CONTRAINTES DE RUL ---
    for i in range(N):
        # Si on répare, on doit finir avant la RUL
        model.Add(arrival[i] + REPAIR_TIME <= deadlines[i] + M * (1 - repaired[i]))

    # --- OBJECTIF ---
    total_repaired = sum(repaired)
    makespan = model.NewIntVar(0, HORIZON, 'makespan')
    model.AddMaxEquality(makespan, [arrival[i] + REPAIR_TIME for i in range(N)])
    
    model.Maximize(total_repaired * 1000 - makespan)

    # --- RÉSOLUTION ---
    solver = cp_model.CpSolver()
    status = solver.Solve(model)

    if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
        print("\n" + "="*50)
        print("🧠 PLAN DE VOL CORRIGÉ (Sans Téléportation)")
        print("="*50)
        
        for i in range(N):
            arr = solver.Value(arrival[i])
            if solver.Value(repaired[i]):
                print(f"✅ [{villes[i]}] Arrivée T+{arr}h -> Réparé à T+{arr+REPAIR_TIME}h (RUL: {deadlines[i]}h)")
            else:
                print(f"❌ [{villes[i]}] NON RÉPARÉ (Arrivée T+{arr}h)")
                
        print("\n📊 SÉQUENCE DE VOL :")
        for i in range(N):
            for j in range(N):
                if i != j and solver.Value(arcs[(i, j)]):
                    print(f"-> Vol de {villes[i]} vers {villes[j]}")
    else:
        print("❌ ÉCHEC : Impossible de trouver un plan de vol viable.")

if __name__ == "__main__":
    test_spatio_temporal_fixed()