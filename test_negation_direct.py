from agent_system_0 import compliance_critic_agent, AgentState

def test_negation():
    print("=== TEST DIRECT DE LA NÉGATION ===")
    
    # On simule l'état du système avec un composant connu
    state = {
        "aircraft_id": "N123AA",
        "fault_code": "BLEED_FAULT_99",
        "component": "Precooler",
        "final_report": ""
    }
    
    # On injecte manuellement la fausse loi piégée
    # (Attention : Pour que ce test marche, le code de agent_system.py doit utiliser une variable globale modifiable)
    import agent_system_0
    
    # On crée un faux vectorstore
    class FakeVectorStore:
        def similarity_search(self, query, k=1):
            from langchain_core.documents import Document
            return [Document(page_content="AD 2099-99-99 | Title: Airbus. Summary: This directive does NOT apply to the precooler system.")]
            
    # On remplace temporairement le vectorstore dans le module
    original_vs = agent_system_0.vectorstore
    agent_system_0.vectorstore = FakeVectorStore()
    
    # On exécute l'agent
    result = compliance_critic_agent(state)
    print(result["final_report"])
    
    # On restaure
    agent_system_0.vectorstore = original_vs

if __name__ == "__main__":
    test_negation()