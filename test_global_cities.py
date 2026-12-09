from agent_system_0 import app as agent_app

def test_global_multi_city():
    print(f"\n{'='*70}")
    print(f"🌍 TEST ULTIME : ROUTAGE MONDIAL (Europe - Asie)")
    print(f"{'='*70}")
    print("Villes : Madrid(0), Séoul(1), Tokyo(2), Pékin(3)")
    print("RUL  : Madrid=4h | Séoul=20h | Tokyo=22h | Pékin=25h")
    print("Temps de vol (heures) :")
    print(" - Madrid -> Séoul=13h | Tokyo=14h | Pékin=12h")
    print(" - Séoul -> Tokyo=2h | Pékin=2h")
    print(" - Tokyo -> Pékin=3h")
    print("Réparation : 2h par avion.\n")
    
    # Matrice des temps de vol (en heures)
    # Ligne 0 = Madrid, Ligne 1 = Séoul, Ligne 2 = Tokyo, Ligne 3 = Pékin
    travel_times = [
        [0, 13, 14, 12],  # Madrid
        [13, 0, 2, 2],    # Séoul
        [14, 2, 0, 3],    # Tokyo
        [12, 2, 3, 0]     # Pékin
    ]
    
    # Incidents de la flotte
    fleet_incidents = [
        {"ville": "Madrid", "rul": 4},
        {"ville": "Séoul", "rul": 20},
        {"ville": "Tokyo", "rul": 22},
        {"ville": "Pékin", "rul": 25}
    ]
    
    # Appel du CERVEAU (LangGraph)
    inputs = {
        "aircraft_id": "F-GLOBAL-01", 
        "fault_code": "BLEED_FAULT_99",
        "fleet_mode": True,    # Active le mode routage
        "fleet_incidents": fleet_incidents,
        "travel_times": travel_times
    }
    
    result = agent_app.invoke(inputs)
    print(result["final_report"])

if __name__ == "__main__":
    test_global_multi_city()