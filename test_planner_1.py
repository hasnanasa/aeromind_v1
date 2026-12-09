from agent_system_0 import app

def test_planner_scenario(nom_scenario, is_rejected, rul_simule, hangar_jours, piece_jours, loi_jours):
    print(f"\n{'='*60}")
    print(f"🚀 TEST PLANIFICATEUR : {nom_scenario}")
    print(f"{'='*60}")
    
    # On prépare les données d'entrée (Scénario)
    inputs = {
        "aircraft_id": "N123AA",
        "fault_code": "BLEED_FAULT_99",
        
        # Si on veut tester un rejet de loi (Warp Drive)
        "force_component": "Warp_Drive" if is_rejected else "Precooler",
        
        # Les contraintes dynamiques
        "rul_days": rul_simule,
        "hangar_available_day": hangar_jours,
        "part_arrival_day": piece_jours,
        "legal_deadline": loi_jours
    }
    
    # On exécute le système
    result = app.invoke(inputs)
    
    # On affiche la partie planification du rapport final
    print("\n[RÉSULTAT DU SYSTÈME] :")
    print(result["final_report"][-300:])

if __name__ == "__main__":
    # 1. Normal (Tout est aligné)
    test_planner_scenario("Normal (Tout est aligné)", is_rejected=False, rul_simule=20, hangar_jours=3, piece_jours=4, loi_jours=10)
    
    # 2. Urgence Absolue (Moteur meurt avant la pièce)
    test_planner_scenario("Urgence Absolue (Moteur meurt avant la pièce)", is_rejected=False, rul_simule=2, hangar_jours=3, piece_jours=4, loi_jours=10)
    
    # 3. Conflit Légal (Loi trop stricte)
    test_planner_scenario("Conflit Légal (Loi trop stricte)", is_rejected=False, rul_simule=20, hangar_jours=3, piece_jours=4, loi_jours=2)
    
    # 4. Maintenance Rejetée
    test_planner_scenario("Maintenance Rejetée (Hors la loi)", is_rejected=True, rul_simule=20, hangar_jours=3, piece_jours=4, loi_jours=10)