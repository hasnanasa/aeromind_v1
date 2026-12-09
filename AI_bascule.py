from ortools.sat.python import cp_model

def solve_routing(rul_marrakech, nom_scenario):
    print(f"\n{'='*70}")
    print(f"🌍 SCÉNARIO : {nom_scenario}")
    print(f"{'='*70}")
    print(f"RUL : Paris=6h | Casablanca=8h | Marrakech={rul_marrakech}h")
    print(f"Vols : Paris->Casa (3h) | Casa->Marrakech (2h) | Paris->Marrakech (4h)")
    print(f"Réparation : 2h par avion.\n")
    
    villes = ["Paris", "Casablanca", "Marrakech"]
    deadlines = [6, 8, rul_marrakech]
    travel_times = [
        [0, 3, 4],  # Depuis Paris
        [3, 0, 2],  # Depuis Casablanca
        [4, 2, 0]   # Depuis Marrakech
    ]
    
    REPAIR_TIME = 2
    HORIZON = 30
    N = 3
    
    model = cp_model.CpModel()
    
    # Variables temporelles
    arrival = [model.NewIntVar(0, HORIZON, f'arrival_{i}') for i in range(N)]
    repaired = [model.NewBoolVar(f'repaired_{i}') for i in range(N)]
    
    # Le mécanicien démarre à Paris (Ville 0) à T=0
    model.Add(arrival[0] == 0)
    
    # Variables de routage (arcs)
    arcs = {}
    for i in range(N):
        for j in range(N):
            if i != j:
                arcs[(i, j)] = model.NewBoolVar(f'arc_{i}_{j}')
    
    # Contrainte de circuit (une seule boucle valide)
    next_node = [model.NewIntVar(0, N, f'next_{i}') for i in range(N)]
    for i in range(N):
        model.Add(next_node[i] == i)  # Par défaut
        for j in range(N):
            if i != j:
                model.Add(next_node[i] == j).OnlyEnforceIf(arcs[(i, j)])
    
    model.AddCircuit([(i, next_node[i]) for i in range(N)])
    
    # Propagation temporelle (Big-M)
    M = 100
    for i in range(N):
        for j in range(N):
            if i != j:
                # Si on va de i à j : t_j >= t_i + (repair_i) + travel_ij
                model.Add(
                    arrival[j] >= arrival[i] + REPAIR_TIME + travel_times[i][j] - M * (1 - arcs[(i, j)])
                )
    
    # Contraintes de RUL
    for i in range(N):
        # Si réparé : on finit avant la RUL
        model.Add(arrival[i] + REPAIR_TIME <= deadlines[i] + M * (1 - repaired[i]))
        # Si non réparé : on peut passer mais on ne répare pas
        model.Add(arrival[i] <= deadlines[i] + M * (1 - repaired[i]))
    
    # Objectif : Maximiser les réparations, minimiser le temps total
    total_repaired = sum(repaired)
    makespan = model.NewIntVar(0, HORIZON, 'makespan')
    model.AddMaxEquality(makespan, [arrival[i] + REPAIR_TIME for i in range(N)])
    
    # Pondération : 1000 points par avion sauvé - 1 point par heure
    model.Maximize(total_repaired * 1000 - makespan)
    
    # Résolution
    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    
    if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
        print("🧠 DÉCISION DE L'IA :")
        avions_sauves = 0
        for i in range(N):
            arr = solver.Value(arrival[i])
            if solver.Value(repaired[i]):
                print(f"  ✅ [{villes[i]}] Arrivée T+{arr}h -> Réparé à T+{arr+REPAIR_TIME}h (RUL: {deadlines[i]}h)")
                avions_sauves += 1
            else:
                print(f"  ❌ [{villes[i]}] NON RÉPARÉ (Arrivée T+{arr}h, RUL: {deadlines[i]}h)")
        
        # Déterminer la route
        route = []
        current = 0
        visited = set()
        while current not in visited:
            visited.add(current)
            route.append(villes[current])
            nxt = solver.Value(next_node[current])
            if nxt == current or nxt >= N:
                break
            current = nxt
        
        print(f"\n📍 Route empruntée : {' → '.join(route)}")
        print(f"📊 Avions sauvés : {avions_sauves}/3")
        print(f"⏱️ Temps total : {solver.Value(makespan)}h")
        
        if len(route) == 2 and route[1] == "Marrakech":
            print("   💡 Choix : VOL DIRECT (rapide, sauve 1 avion).")
        elif len(route) == 3:
            print("   💡 Choix : VOL INDIRECT avec CASCADE (plus lent, sauve 2 avions).")
    else:
        print("❌ ÉCHEC : Aucun plan viable.")


if __name__ == "__main__":
    print("🔬 ANALYSE COMPARATIVE : VOL DIRECT vs VOL INDIRECT (CASCADE)")
    
    # Cas 1 : Marrakech est urgente -> Vol Direct forcé
    solve_routing(rul_marrakech=5, nom_scenario="CAS 1 : Marrakech URGENTE (RUL=5h)")
    
    # Cas 2 : Marrakech peut attendre -> Vol Indirect (Cascade) possible
    solve_routing(rul_marrakech=10, nom_scenario="CAS 2 : Marrakech peut attendre (RUL=10h)")
    
    # Cas 3 : Marrakech a beaucoup de temps -> L'IA pourrait même ignorer Casa
    solve_routing(rul_marrakech=12, nom_scenario="CAS 3 : Marrakech très flexible (RUL=12h)")