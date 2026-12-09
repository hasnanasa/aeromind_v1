from agent_system_0 import app as agent_app

def test_fleet_end_to_end():
    print(f"\n{'='*70}")
    print(f"🌍 TEST CORE : ROUTAGE DE FLOTTE INTÉGRÉ AU CERVEAU (LangGraph)")
    print(f"{'='*70}")
    
    inputs = {
        "aircraft_id": "F-A01",
        "fault_code": "BLEED_FAULT_99",
        "fleet_mode": True, # 🚨 Active le mode flotte
        
        "fleet_incidents": [
            {"ville": "Paris", "rul": 6},
            {"ville": "Casablanca", "rul": 8},
            {"ville": "Marrakech", "rul": 10}
        ],
        "travel_times": [
            [0, 3, 4],  # Paris
            [3, 0, 2],  # Casa
            [4, 2, 0]   # Marrakech
        ]
    }
    
    result = agent_app.invoke(inputs)
    print(result["final_report"])

if __name__ == "__main__":
    test_fleet_end_to_end()