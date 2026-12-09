from ortools.sat.python import cp_model

def solve_routing_math():
    print("🚀 RÉSOLUTION MATHÉMATIQUE DU PROBLÈME DE ROUTAGE")
    print("Villes : 0=Madrid, 1=Séoul, 2=Tokyo, 3=Pékin")
    
    # Matrice des temps de vol (en heures)
    travel_times = [
        [0, 13, 14, 12],  # 0 Madrid
        [13, 0, 2, 2],    # 1 Séoul
        [14, 2, 0, 3],    # 2 Tokyo
        [12, 2, 3, 0]     # 3 Pékin
    ]
    
    # RUL (Deadlines)
    deadlines = [4, 25, 30, 20] 
    
    REPAIR_TIME = 2
    N = 4
    HORIZON = 100

    model = cp_model.CpModel()

    # Variables: Heure d'arrivée, Heure de départ, Réparé (oui/non)
    t = [model.NewIntVar(0, HORIZON, f'arrivee_{i}') for i in range(N)]
    d = [model.NewIntVar(0, HORIZON, f'depart_{i}') for i in range(N)]
    r = [model.NewBoolVar(f'repare_{i}') for i in range(N)]

    # Le mécanicien part de Madrid (0) à T=0
    model.Add(t[0] == 0)

    # Lien entre arrivée, départ et réparation
    for i in range(N):
        # Si on répare, on reste 2h. Sinon on part immédiatement.
        model.Add(d[i] == t[i] + REPAIR_TIME).OnlyEnforceIf(r[i])
        model.Add(d[i] == t[i]).OnlyEnforceIf(r[i].Not())
        # Si on répare, on doit finir avant la RUL
        model.Add(d[i] <= deadlines[i]).OnlyEnforceIf(r[i])

    # Variables de routage (arcs)
    arcs = {}
    for i in range(N):
        for j in range(N):
            if i != j:
                arcs[(i, j)] = model.NewBoolVar(f'vol_{i}_{j}')

    # Contrainte : On forme un circuit fermé (on visite les villes et on revient)
    model.AddCircuit([(i, j, arcs[(i, j)]) for i in range(N) for j in range(N) if i != j])

    # Propagation du temps (Big-M)
    M = 100
    for i in range(N):
        for j in range(N):
            if i != j:
                # Si on va de i à j, l'arrivée à j est APRÈS le départ de i + temps de vol
                model.Add(t[j] >= d[i] + travel_times[i][j] - M * (1 - arcs[(i, j)]))

    # Objectif : Maximiser les avions sauvés, minimiser le temps de retour à Madrid
    total_sauves = sum(r)
    makespan = model.NewIntVar(0, HORIZON, 'makespan')
    model.Add(makespan == t[0]) # t[0] est maintenant le temps de RETOUR à Madrid
    
    model.Maximize(total_sauves * 10000 - makespan)

    # Résolution
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 10.0
    status = solver.Solve(model)

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        print("\n✅ SOLUTION MATHÉMATIQUE TROUVÉE")
        print(f"Avions sauvés : {solver.Value(total_sauves)}/4")
        print(f"Temps total du périple : {solver.Value(makespan)}h")
        
        noms = ["Madrid", "Séoul", "Tokyo", "Pékin"]
        for i in range(N):
            if solver.Value(r[i]):
                print(f" - {noms[i]} : Arrivée {solver.Value(t[i])}h, Réparé à {solver.Value(d[i])}h (RUL {deadlines[i]})")
            else:
                print(f" - {noms[i]} : SACRIFIÉ (Arrivée {solver.Value(t[i])}h, RUL {deadlines[i]})")
                
        print("\nSéquence de vol :")
        for i in range(N):
            for j in range(N):
                if i != j and solver.Value(arcs[(i, j)]):
                    print(f" -> Vol de {noms[i]} vers {noms[j]}")
    else:
        print("❌ Aucune solution mathématique possible.")

if __name__ == "__main__":
    solve_routing_math()