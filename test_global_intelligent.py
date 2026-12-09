from agent_system_0 import app as agent_app

def test_global_intelligent():
    print(f"\n{'='*70}")
    print(f"🌍 TEST MONDIAL : INTELLIGENCE SPATIO-TEMPORELLE")
    print(f"{'='*70}")
    
    # Madrid(0), Séoul(1), Tokyo(2), Pékin(3)
    travel_times = [
        [0, 13, 14, 12],  # Madrid
        [13, 0, 2, 2],    # Séoul
        [14, 2, 0, 3],    # Tokyo
        [12, 2, 3, 0]     # Pékin
    ]
    
    # Données réalistes : Les vols longs laissent plus de temps de RUL
    fleet_incidents = [
        {"ville": "Madrid", "rul": 4},
        {"ville": "Séoul", "rul": 25},
        {"ville": "Tokyo", "rul": 30},
        {"ville": "Pékin", "rul": 20}
    ]
    
    inputs = {
        "aircraft_id": "F-A01", # On utilise un avion existant pour passer le Neo4j
        "fault_code": "BLEED_FAULT_99",
        "fleet_mode": True,
        "fleet_incidents": fleet_incidents,
        "travel_times": travel_times
    }
    
    result = agent_app.invoke(inputs)
    print(result["final_report"])

if __name__ == "__main__":
    test_global_intelligent()