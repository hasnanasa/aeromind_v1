from agent_system_0 import app

def run_non_linear_test(desc, rul, hangar, part, law):
    print(f"\n{'='*70}")
    print(f"📈 TEST NON-LINÉAIRE : {desc}")
    print(f"{'='*70}")
    
    inputs = {
        "aircraft_id": "F-A01", 
        "fault_code": "BLEED_FAULT_99",
        "rul_days": rul,
        "hangar_available_day": hangar,
        "part_arrival_day": part,
        "legal_deadline": law
    }
    
    result = app.invoke(inputs)
    print(result["final_report"])

if __name__ == "__main__":
    # TEST 1 : On peut planifier à J+2 (Pas de pénalité, coût faible)
    # RUL=10, Hangar=1, Pièce=2
    # Le planificateur va choisir J+2. Coût = 2 * 5000 = 10 000 $. (Pas de pénalité car 2 <= 3).
    run_non_linear_test(
        desc="Planification Rapide (Sous le seuil de pénalité)", 
        rul=10, hangar=1, part=2, law=10
    )

    # TEST 2 : On est OBLIGÉ d'attendre la pièce à J+5 (Déclenchement de la falaise)
    # RUL=15, Hangar=2, Pièce=5
    # Le planificateur DOIT attendre J+5 (car la pièce arrive à J+5).
    # Coût = (5 * 5000) + 50 000 de pénalité = 75 000 $.
    # L'IA va nous dire que le coût explose à cause du dépassement du seuil.
    run_non_linear_test(
        desc="Attente Logistique Longue (Déclenchement de la falaise)", 
        rul=15, hangar=2, part=5, law=15
    )

    # TEST 3 : Le Choix Cornélien
    # RUL=12, Hangar=1, Pièce=6
    # Si on attend la pièce standard (J+6) : Coût = 30k + 50k (pénalité) = 80k.
    # L'IA va nous dire "Attention, ça coûte cher". 
    run_non_linear_test(
        desc="Conflit Logistique Critique", 
        rul=12, hangar=1, part=6, law=15
    )