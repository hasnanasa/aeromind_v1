from ortools.sat.python import cp_model

def test_ultra_complexe():
    print(f"\n{'='*70}")
    print(f"🌪️ TEST ULTIME : CASCADES PHYSIQUES & COÛTS NON-LINÉAIRES")
    print(f"{'='*70}")
    print("Situation : RUL=6j | Hangar=J+1 | Loi=J+10")
    print("Règles physiques (Effet Domino) :")
    print(" - Si > J+2 : Bleed Valve endommagée (+15k)")
    print(" - Si > J+4 : Compresseur endommagé (+40k)")
    print("Règles financières (Falaise) :")
    print(" - Jours 1-2 : 5k/j | Jours 3-4 : 10k/j | Jours 5+ : 25k/j")
    
    # Options de pièces : (nom, jour_arrivee, cout_piece)
    options = [
        ("Standard (J+5)", 5, 10000),
        ("Express (J+3)", 3, 25000),
        ("OEM (J+1)", 1, 45000)
    ]
    
    model = cp_model.CpModel()
    
    # 1. VARIABLES DE DÉCISION
    d = model.NewIntVar(0, 10, 'jour')
    
    opt_standard = model.NewBoolVar('opt_standard')
    opt_express = model.NewBoolVar('opt_express')
    opt_oem = model.NewBoolVar('opt_oem')
    model.AddExactlyOne([opt_standard, opt_express, opt_oem])
    
    # 2. CONTRAINTES DE DISPONIBILITÉ
    model.Add(d >= 5).OnlyEnforceIf(opt_standard)
    model.Add(d >= 3).OnlyEnforceIf(opt_express)
    model.Add(d >= 1).OnlyEnforceIf(opt_oem)
    
    # Contraintes physiques et légales
    model.Add(d >= 1) # Hangar
    model.Add(d <= 6) # Moteur (RUL)
    model.Add(d <= 10) # Loi FAA
    
    # 3. LOGIQUE DES CASCADES (Non-linéaire physique)
    cascade_1 = model.NewBoolVar('cascade_bleed')
    model.Add(d > 2).OnlyEnforceIf(cascade_1)
    model.Add(d <= 2).OnlyEnforceIf(cascade_1.Not())
    
    cascade_2 = model.NewBoolVar('cascade_compressor')
    model.Add(d > 4).OnlyEnforceIf(cascade_2)
    model.Add(d <= 4).OnlyEnforceIf(cascade_2.Not())
    
    # 4. COÛT D'IMMOBILISATION PAR PALIER (Non-linéaire financier)
    # Si d <= 2 : cout = d * 5k
    # Si d <= 4 : cout = 10k + (d-2)*10k
    # Si d > 4 : cout = 30k + (d-4)*25k
    excess_jour_3 = model.NewIntVar(0, 10, 'excess_3')
    model.Add(excess_jour_3 >= d - 2) # Jours au-delà de 2
    
    excess_jour_5 = model.NewIntVar(0, 10, 'excess_5')
    model.Add(excess_jour_5 >= d - 4) # Jours au-delà de 4
    
    # Formule mathématique du coût d'immobilisation
    # 5k par jour + 5k de plus si on dépasse 2 jours + 15k de plus si on dépasse 4 jours
    cout_immobilisation = (d * 5000) + (excess_jour_3 * 5000) + (excess_jour_5 * 15000)
    
    # 5. COÛT DE LA PIÈCE
    cout_piece = model.NewIntVar(0, 100000, 'cout_piece')
    model.Add(cout_piece == 10000).OnlyEnforceIf(opt_standard)
    model.Add(cout_piece == 25000).OnlyEnforceIf(opt_express)
    model.Add(cout_piece == 45000).OnlyEnforceIf(opt_oem)
    
    # 6. COÛT DES CASCADES
    cout_cascade = (cascade_1 * 15000) + (cascade_2 * 40000)
    
    # 7. FONCTION OBJECTIF
    total_cost = cout_piece + cout_immobilisation + cout_cascade
    model.Minimize(total_cost)
    
    # --- RÉSOLUTION ---
    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    
    if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
        best_day = solver.Value(d)
        cost = solver.ObjectiveValue()
        c_piece = solver.Value(cout_piece)
        c_immo = solver.Value(cout_immobilisation)
        c_casc = solver.Value(cout_cascade)
        
        # Identifier la pièce choisie
        nom_piece = "Standard"
        if solver.Value(opt_express): nom_piece = "Express"
        if solver.Value(opt_oem): nom_piece = "OEM"
        
        print("\n" + "="*50)
        print("🧠 DÉCISION DU SOLVEUR (OR-TOOLS)")
        print("="*50)
        print(f"Date d'intervention choisie : J+{best_day}")
        print(f"Pièce sélectionnée : {nom_piece}")
        print(f"Cascade Bleed Valve déclenchée ? : {'OUI (+15k)' if solver.Value(cascade_1) else 'NON'}")
        print(f"Cascade Compresseur déclenchée ? : {'OUI (+40k)' if solver.Value(cascade_2) else 'NON'}")
        print(f"\nDétail du coût total optimisé : {cost} $")
        print(f" - Coût Pièce : {c_piece} $")
        print(f" - Coût Immobilisation (paliers) : {c_immo} $")
        print(f" - Coût des Cascades : {c_casc} $")
        
    else:
        print("❌ ÉCHEC : Aucune solution mathématique possible.")

if __name__ == "__main__":
    test_ultra_complexe()