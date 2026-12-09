from ortools.sat.python import cp_model

def test_workshop_puzzle():
    print(f"\n{'='*70}")
    print(f"🧩 TEST DE FRONTIÈRE : PUZZLE DE L'ATELIER (Job Shop Scheduling)")
    print(f"{'='*70}")
    print("Avion A (RUL=8j) | Avion B (RUL=10j)")
    print("Processus : Inspection (1j) -> Réparation (2j) -> Certification (1j)")
    print("Ressources : 1 Hangar (exclusif) | 1 Inspecteur | 1 Mécanicien")
    
    model = cp_model.CpModel()
    horizon = 20
    
    tasks = [
        {'nom': 'A_Insp', 'duree': 1, 'machine': 'Inspecteur'},
        {'nom': 'A_Repa', 'duree': 2, 'machine': 'Mecano'},
        {'nom': 'A_Cert', 'duree': 1, 'machine': 'Inspecteur'},
        {'nom': 'B_Insp', 'duree': 1, 'machine': 'Inspecteur'},
        {'nom': 'B_Repa', 'duree': 2, 'machine': 'Mecano'},
        {'nom': 'B_Cert', 'duree': 1, 'machine': 'Inspecteur'},
    ]
    
    starts, ends, intervals = {}, {}, {}
    
    # 1. CRÉATION DES TÂCHES ET INTERVALLES
    for t in tasks:
        start = model.NewIntVar(0, horizon, f"start_{t['nom']}")
        end = model.NewIntVar(0, horizon, f"end_{t['nom']}")
        
        # On lie explicitement le début et la fin avec la durée
        model.Add(end == start + t['duree']) 
        
        interval = model.NewIntervalVar(start, t['duree'], end, f"interval_{t['nom']}")
        
        starts[t['nom']] = start
        ends[t['nom']] = end
        intervals[t['nom']] = interval
        
    # 2. CONTRAINTES DE PRÉCÉDENCE
    # Avion A
    model.Add(starts['A_Repa'] >= ends['A_Insp'])
    model.Add(starts['A_Cert'] >= ends['A_Repa'])
    # Avion B
    model.Add(starts['B_Repa'] >= ends['B_Insp'])
    model.Add(starts['B_Cert'] >= ends['B_Repa'])
    
    # 3. RESSOURCES PARTAGÉES
    # Le Mécanicien
    model.AddNoOverlap([intervals['A_Repa'], intervals['B_Repa']])
    # L'Inspecteur (fait les inspections ET les certifications)
    model.AddNoOverlap([intervals['A_Insp'], intervals['A_Cert'], 
                        intervals['B_Insp'], intervals['B_Cert']])
                        
    # 4. LE HANGAR (LA CORRECTION EST ICI)
    # On crée une variable de durée pour le hangar
    duree_hangar_A = model.NewIntVar(0, horizon, 'duree_hangar_A')
    model.Add(duree_hangar_A == ends['A_Cert'] - starts['A_Insp'])
    hangar_A = model.NewIntervalVar(starts['A_Insp'], duree_hangar_A, ends['A_Cert'], 'hangar_A')
    
    duree_hangar_B = model.NewIntVar(0, horizon, 'duree_hangar_B')
    model.Add(duree_hangar_B == ends['B_Cert'] - starts['B_Insp'])
    hangar_B = model.NewIntervalVar(starts['B_Insp'], duree_hangar_B, ends['B_Cert'], 'hangar_B')
    
    model.AddNoOverlap([hangar_A, hangar_B])

    # 5. DEADLINES (RUL)
    model.Add(ends['A_Cert'] <= 8)  
    model.Add(ends['B_Cert'] <= 10) 

    # 6. OBJECTIF
    makespan = model.NewIntVar(0, horizon, 'makespan')
    model.AddMaxEquality(makespan, [ends['A_Cert'], ends['B_Cert']])
    model.Minimize(makespan)
    
    # --- RÉSOLUTION ---
    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    
    if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
        print("\n" + "="*50)
        print("🧠 ORDONNANCEMENT TROUVÉ (JOB SHOP)")
        print("="*50)
        
        taches_planifiees = []
        for t in tasks:
            taches_planifiees.append((solver.Value(starts[t['nom']]), t))
        
        taches_planifiees.sort(key=lambda x: x[0])
        
        for start, t in taches_planifiees:
            end = start + t['duree']
            print(f"J+{start} à J+{end} : {t['nom']} (sur {t['machine']})")
            
        print(f"\nTemps total de maintenance : {solver.Value(makespan)} jours.")
        print("\n📊 L'IA a optimisé l'utilisation du Hangar, de l'Inspecteur et du Mécanicien.")
    else:
        print("❌ ÉCHEC : Aucun ordonnancement possible avec ces contraintes.")

if __name__ == "__main__":
    test_workshop_puzzle()