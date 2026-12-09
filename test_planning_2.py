from agent_system_0 import app

def run_robust_test(nom_scenario, rul_days, hangar_day, part_day, law_day):
    print(f"\n{'='*60}")
    print(f"🔥 STRESS TEST : {nom_scenario}")
    print(f"{'='*60}")
    print(f"-> Contraintes : RUL={rul_days}j | Hangar=J+{hangar_day} | Pièce=J+{part_day} | Loi=J+{law_day}")
    
    # On force le composant "Precooler" pour s'assurer que le Critic Agent valide la loi
    inputs = {
        "aircraft_id": "N123AA",
        "fault_code": "BLEED_FAULT_99",
        "force_component": "Precooler",
        "rul_days": rul_days,
        "hangar_available_day": hangar_day,
        "part_arrival_day": part_day,
        "legal_deadline": law_day
    }
    
    result = app.invoke(inputs)
    rapport = result["final_report"]
    
    # On isole la partie planification pour une lecture facile
    if "PLANIFICATION DE LA MAINTENANCE" in rapport:
        plan = rapport.split("PLANIFICATION DE LA MAINTENANCE")[1].strip()
        print(f"✅ SUCCÈS (Plan trouvé) :\n{plan}")
    elif "ÉCHEC DE PLANIFICATION" in rapport:
        print(f"🛡️ SÉCURITÉ (Échec détecté) :\n❌ Le planificateur a refusé de planifier (Conflit de contraintes).")
    elif "PLANIFICATION SUSPENDUE" in rapport:
        print(f"⚠️ SUSPENDU :\n❌ En attente de revue humaine.")

if __name__ == "__main__":
    
    # =================================================================
    # TEST 1 : L'Avion est déjà en panne (RUL = 0)
    # =================================================================
    # Le moteur est mort. Le planificateur ne doit PAS proposer de date.
    run_robust_test(
        nom_scenario="Panne Totale (RUL = 0)",
        rul_days=0, 
        hangar_day=1, 
        part_day=1, 
        law_day=10
    )

    # =================================================================
    # TEST 2 : L'Urgence Absolue (AOG - Aircraft On Ground)
    # =================================================================
    # Tout est disponible immédiatement (J+0) et le moteur est presque mort (J+1).
    # Le planificateur doit choisir J+0 (intervention immédiate).
    run_robust_test(
        nom_scenario="Urgence Absolue (Tout à J+0)",
        rul_days=1, 
        hangar_day=0, 
        part_day=0, 
        law_day=10
    )

    # =================================================================
    # TEST 3 : L'Attente Logistique Extrême
    # =================================================================
    # La pièce met 20 jours à arriver, la loi laisse 30 jours, et le moteur tient 25 jours.
    # Le planificateur doit choisir J+20 (le plus tôt possible pour minimiser les coûts).
    run_robust_test(
        nom_scenario="Logistique Extrême (Pièce à J+20)",
        rul_days=25, 
        hangar_day=2, 
        part_day=20, 
        law_day=30
    )

    # =================================================================
    # TEST 4 : Contraintes Négatives (Erreur de saisie humaine)
    # =================================================================
    # Imaginons qu'un utilisateur entre "-5" jours pour le hangar par erreur.
    # Le système doit-il planter ou s'adapter ?
    run_robust_test(
        nom_scenario="Erreur de Saisie (Jours Négatifs)",
        rul_days=10, 
        hangar_day=-5, 
        part_day=-2, 
        law_day=10
    )