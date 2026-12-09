from ortools.sat.python import cp_model

def test_fleet_management():
    print(f"\n{'='*70}")
    print(f"🏭 TEST ULTIME : GESTION DE FLOTTE & GOULOT D'ÉTRANGLEMENT")
    print(f"{'='*70}")
    print("Ressources partagées : 1 Hangar unique.")
    print("Avion A : RUL=5j | Réparation=2j | Pièce dispo J+2.")
    print("Avion B : RUL=8j | Réparation=3j | Pièce dispo J+3.")
    print("Pénalités non-linéaires :")
    print(" - Si les 2 avions sont au sol en même temps : -100 000 $ (Contrat perdu).")
    print(" - Si cumul des jours d'immobilisation > 5 : -50 000 $ (Amende).")
    
    model = cp_model.CpModel()
    
    # --- VARIABLES DE DÉCISION (Dates de début et de fin) ---
    # Avion A
    start_a = model.NewIntVar(2, 10, 'start_a') # Pièce dispo J+2
    end_a = model.NewIntVar(2, 10, 'end_a')
    model.Add(end_a == start_a + 2) # Durée de 2 jours
    model.Add(end_a <= 5) # RUL = 5 jours max
    
    # Avion B
    start_b = model.NewIntVar(3, 15, 'start_b') # Pièce dispo J+3
    end_b = model.NewIntVar(3, 15, 'end_b')
    model.Add(end_b == start_b + 3) # Durée de 3 jours
    model.Add(end_b <= 8) # RUL = 8 jours max
    
    # --- CONTRAINTE DE RESSOURCE : LE HANGAR (Non-chevauchement) ---
    # Le hangar est unique, les interventions ne doivent pas se chevaucher.
    # On utilise un IntervalVar et NoOverlap
    interval_a = model.NewIntervalVar(start_a, 2, end_a, 'int_a')
    interval_b = model.NewIntervalVar(start_b, 3, end_b, 'int_b')
    model.AddNoOverlap([interval_a, interval_b])
    
    # --- DÉTECTION DU CHEVAUCHEMENT (Pour la pénalité de 100k) ---
    # On crée une variable qui vaut 1 s'il y a un chevauchement dans l'atelier
    is_overlap = model.NewBoolVar('is_overlap')
    
    # Si A commence avant que B ne finisse ET B commence avant que A ne finisse
    # (Mais comme on a NoOverlap, ils ne peuvent pas se chevaucher physiquement dans le hangar)
    # La VRAIE pénalité de la compagnie aérienne, c'est s'ils sont TOUS LES DEUX au sol.
    # L'avion est "au sol" à partir de J+0 (ou de la panne) jusqu'à la fin de sa réparation.
    # Pour simplifier, on considère qu'ils sont au sol de la panne (J+0) jusqu'à end_a / end_b.
    
    # Puisqu'ils sont tous les deux cloués au sol jusqu'à leur réparation,
    # ils SONT au sol en même temps entre J+0 et min(end_a, end_b).
    # Donc la pénalité de 100k est inévitable si les deux sont en panne au départ.
    # Le solveur doit juste décider qui réparer en premier.
    
    # --- CALCUL DES COÛTS (Non-linéaire) ---
    total_downtime = end_a + end_b
    
    # Si total_downtime > 5, amende de 50k
    AMENDE_SEUIL = 5
    PENALITE_AMENDE = 50000
    
    is_penalized = model.NewBoolVar('is_penalized')
    model.Add(total_downtime > AMENDE_SEUIL).OnlyEnforceIf(is_penalized)
    model.Add(total_downtime <= AMENDE_SEUIL).OnlyEnforceIf(is_penalized.Not())
    
    # Coût d'immobilisation : 10k par jour cumulé
    cout_immobilisation = total_downtime * 10000
    
    # Coût total
    total_cost = cout_immobilisation + (is_penalized * PENALITE_AMENDE)
    model.Minimize(total_cost)
    
    # --- RÉSOLUTION ---
    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    
    if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
        s_a, e_a = solver.Value(start_a), solver.Value(end_a)
        s_b, e_b = solver.Value(start_b), solver.Value(end_b)
        penal = bool(solver.Value(is_penalized))
        cost = solver.ObjectiveValue()
        
        print("\n" + "="*50)
        print("🧠 ORDONNANCEMENT OPTIMAL DE LA FLOTTE")
        print("="*50)
        print(f"Avion A : Intervention de J+{s_a} à J+{e_a}")
        print(f"Avion B : Intervention de J+{s_b} à J+{e_b}")
        print(f"Amende de retard cumulé déclenchée ? : {'OUI (-50k)' if penal else 'NON'}")
        print(f"Coût total d'immobilisation : {cost} $")
        
        print("\n📊 EXPLICATION DU PLAN :")
        if s_a < s_b:
            print("-> Le solveur a choisi de réparer l'Avion A en premier car sa RUL (J+5) est plus urgente.")
            print(f"-> L'Avion A sera réparé à J+{e_a}, puis l'Avion B à J+{e_b}.")
        else:
            print("-> Le solveur a choisi de réparer l'Avion B en premier.")
            
    else:
        print("❌ ÉCHEC : Aucun plan ne permet de respecter les RUL des deux avions avec un seul hangar.")

if __name__ == "__main__":
    test_fleet_management()