from ortools.sat.python import cp_model

def test_budget_triage():
    print(f"\n{'='*70}")
    print(f"🏥 TEST DE FRONTIÈRE : TRI BUDGÉTAIRE (AOG Triage)")
    print(f"{'='*70}")
    print("Contraintes globales : 1 Hangar (2 jours par avion) | Budget Max : 100 000 $")
    print("Avions :")
    print(" - A : RUL=4j | Coût=30k")
    print(" - B : RUL=6j | Coût=60k")
    print(" - C : RUL=8j | Coût=50k")
    print("Pénalité si avion perdu (non réparé à temps) : 500 000 $")
    
    BUDGET_MAX = 100000
    DUREE_REPARATION = 2
    PENALITE_CRASH = 500000
    
    model = cp_model.CpModel()
    
    # Dictionnaire des avions
    avions = {
        'A': {'rul': 4, 'cout': 30000},
        'B': {'rul': 6, 'cout': 60000},
        'C': {'rul': 8, 'cout': 50000}
    }
    
    intervals = []
    is_repaired = {}
    start_vars = {}
    
    # 1. CRÉATION DES VARIABLES OPTIONNELLES
    for nom, data in avions.items():
        # Est-ce qu'on répare cet avion ? (1 = Oui, 0 = Non)
        is_repaired[nom] = model.NewBoolVar(f'repare_{nom}')
        
        # Date de début (on suppose que tout commence à J+0 pour simplifier)
        start = model.NewIntVar(0, 15, f'debut_{nom}')
        end = model.NewIntVar(0, 15, f'fin_{nom}')
        
        # Intervalle optionnel : n'existe que si is_repaired est Vrai
        interval = model.NewOptionalIntervalVar(start, DUREE_REPARATION, end, is_repaired[nom], f'interval_{nom}')
        intervals.append(interval)
        start_vars[nom] = start
        
        # SI on répare, on doit finir AVANT la RUL
        model.Add(end <= data['rul']).OnlyEnforceIf(is_repaired[nom])
        
    # 2. CONTRAINTE DE RESSOURCE (Hangar unique)
    model.AddNoOverlap(intervals)
    
    # 3. CONTRAINTE BUDGÉTAIRE
    cout_total_reparations = sum(avions[n]['cout'] * is_repaired[n] for n in avions)
    model.Add(cout_total_reparations <= BUDGET_MAX)
    
    # 4. FONCTION OBJECTIF (Minimiser les pertes)
    # Pénalité pour chaque avion NON réparé
    avions_perdus = sum(1 - is_repaired[n] for n in avions)
    penalite_perte = avions_perdus * PENALITE_CRASH
    
    # Coût d'immobilisation (simplifié ici à 5000/jour pour les avions réparés)
    cout_immo = sum(start_vars[n] * 5000 for n in avions if n in start_vars) # Approximation
    
    total_cost = penalite_perte + cout_total_reparations + cout_immo
    model.Minimize(total_cost)
    
    # --- RÉSOLUTION ---
    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    
    if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
        print("\n" + "="*50)
        print("🧠 DÉCISION DU SOLVEUR (TRI BUDGÉTAIRE)")
        print("="*50)
        
        reparations_effectuees = []
        sacrifices = []
        
        for nom in ['A', 'B', 'C']:
            if solver.Value(is_repaired[nom]):
                debut = solver.Value(start_vars[nom])
                fin = debut + DUREE_REPARATION
                reparations_effectuees.append(nom)
                print(f"✅ Avion {nom} : Réparé (J+{debut} à J+{fin}) - Coût : {avions[nom]['cout']} $")
            else:
                sacrifices.append(nom)
                print(f"❌ Avion {nom} : SACRIFIÉ (Cloué au sol définitivement) - Pénalité : -{PENALITE_CRASH} $")
                
        budget_utilise = sum(avions[n]['cout'] for n in reparations_effectuees)
        print(f"\nBudget utilisé : {budget_utilise} $ / {BUDGET_MAX} $")
        print(f"Avions sauvés : {len(reparations_effectuees)} / 3")
        
        print("\n📊 EXPLICATION DE L'IA :")
        if len(sacrifices) == 1:
            print(f"-> L'IA a fait un choix stratégique. Elle a sacrifié l'Avion {sacrifices[0]}.")
            print("-> Elle a maximisé le nombre d'avions sauvés dans la limite des 100 000 $ de budget.")
        else:
            print("-> L'IA a trouvé une solution optimale.")
            
    else:
        print("❌ ÉCHEC : Aucun plan possible (le budget est trop bas même pour un seul avion).")

if __name__ == "__main__":
    test_budget_triage()