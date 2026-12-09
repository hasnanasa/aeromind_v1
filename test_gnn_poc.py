from agent_system import app as agent_app

def test_neural_poc():
    print(f"\n{'='*70}")
    print(f"🧠 TEST DE LA PREUVE DE CONCEPT (GNN + RL + GÉOMÉTRIE)")
    print(f"{'='*70}")
    
    inputs = {
        "aircraft_id": "F-A01", # Avion existant dans Neo4j
        "fault_code": "BLEED_FAULT_99",
        "use_neural_routing": True, # Active le mode neuronal
        "fleet_incidents": [] # Le GNN va utiliser ses propres coordonnées
    }
    
    result = agent_app.invoke(inputs)
    print(result["final_report"])

if __name__ == "__main__":
    test_neural_poc()