from agent_system_0 import app as agent_app

def run_real_end_to_end():
    print(f"\n{'='*70}")
    print(f"🌪️ TEST END-TO-END : Neo4j + RAG + OR-Tools Multi-Scénarios")
    print(f"{'='*70}")
    
    # On simule un avion avec un Precooler en fin de vie (RUL=5)
    # Le système va chercher la loi FAA, puis évaluer les 3 options logistiques.
    inputs = {
        "aircraft_id": "F-A01", 
        "fault_code": "BLEED_FAULT_99",
        "rul_days": 5,              # L'avion meurt à J+5
        "hangar_available_day": 1,  # Hangar prêt à J+1
        "legal_deadline": 10,       # Loi FAA à J+10
        # 🚨 LA VRAIE DIFFÉRENCE : On donne les options logistiques
        "part_options": [
            {"nom": "Standard (J+6)", "jour": 6, "cout": 10000},
            {"nom": "Express (J+3)", "jour": 3, "cout": 30000},
            {"nom": "Cannibalisation (J+0)", "jour": 0, "cout": 50000}
        ]
    }
    
    # Appel du VRAI cerveau multi-agents (Neo4j -> RAG -> Planner)
    result = agent_app.invoke(inputs)
    
    print("\n" + result["final_report"])

if __name__ == "__main__":
    run_real_end_to_end()