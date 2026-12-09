from ortools.sat.python import cp_model

def optimize_maintenance_schedule(aircraft_id, rul_predit, legal_deadline_days=10):
    print(f"\n--- [Planner Agent] Optimisation de la maintenance pour {aircraft_id} ---")
    
    # --- LES CONTRAINTES DU MONDE RÉEL ---
    hangar_available_day = 3  # Le hangar est dispo dans 3 jours
    part_arrival_day = 4      # La pièce arrive dans 4 jours
    downtime_cost_per_day = 5000 # Perte d'exploitation par jour d'immobilisation
    
    # Conversion de la RUL (en cycles) en jours (approximation : 1 cycle = 1 jour)
    max_days_before_failure = int(rul_predit) 
    
    print(f"1. [Données] RUL : {max_days_before_failure} jours. Deadline FAA : {legal_deadline_days} jours.")
    print(f"2. [Contraintes] Hangar dispo à J+{hangar_available_day}. Pièce dispo à J+{part_arrival_day}.")

    # --- LE MODELE MATHEMATIQUE ---
    model = cp_model.CpModel()
    
    # Variable de décision : Quel jour 'd' planifier la maintenance ? (de 0 à 15 jours)
    d = model.NewIntVar(0, 15, 'jour_maintenance')
    
    # Contraintes physiques et légales
    model.Add(d >= hangar_available_day) # On ne peut pas avant le hangar
    model.Add(d >= part_arrival_day)     # On ne peut pas avant la pièce
    model.Add(d <= legal_deadline_days)  # On ne doit pas dépasser la loi FAA
    model.Add(d < max_days_before_failure) # On doit réparer AVANT la panne totale
    
    # Objectif : Minimiser le coût total (Plus on attend, plus l'immobilisation coûte cher)
    model.Minimize(d * downtime_cost_per_day)
    
    # --- RESOLUTION ---
    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    
    if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
        best_day = solver.Value(d)
        cost = solver.ObjectiveValue()
        print(f"\n✅ PLANIFICATION RÉUSSIE")
        print(f"   -> Date optimale : Dans {best_day} jours.")
        print(f"   -> Coût d'immobilisation estimé : {cost} $")
        print(f"   -> Statut : Respecte les contraintes FAA et physiques.")
        return best_day
    else:
        print(f"\n❌ ÉCHEC : Aucune solution possible !")
        print(f"   -> Raison : Impossible de respecter à la fois la loi FAA ({legal_deadline_days}j) et la date de panne ({max_days_before_failure}j).")
        print(f"   -> Action : Il faut commander la pièce en urgence (AOG) ou annuler des vols.")
        return None

# Test direct du planificateur
if __name__ == "__main__":
    # Simulation : Moteur critique (RUL = 6 jours), Loi stricte (10 jours)
    optimize_maintenance_schedule("N123AA", rul_predit=6, legal_deadline_days=10)