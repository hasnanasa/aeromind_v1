import pandas as pd
from agent_system_0 import app
from neo4j import GraphDatabase
from langchain_core.documents import Document
import agent_system_0 # Pour pouvoir modifier temporairement la base vectorielle

def run_deep_tests_2():
    print("\n" + "="*60)
    print("🔥 LANCEMENT DES TESTS DEEP 2 (LIMITES DU SYSTÈME)")
    print("="*60)

    # --- TEST 12 : Conflit Boeing / Airbus ---
    print(f"\n{'='*50}")
    print("🚀 TEST 12 : Conflit de Modèle (Recherche Boeing pour un Airbus)")
    print(f"{'='*50}")
    
    # On injecte temporairement une loi Boeing pour piéger le RAG
    fake_boeing_law = Document(
        page_content="AD 2022-99-99 | Title: Boeing 737. Summary: Inspect the precooler for cracks on Boeing 737-800.",
        metadata={"source": "Fake_Boeing"}
    )
    import chromadb
    # On crée une fausse base de données pour ce test
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    temp_vectorstore = Chroma.from_documents([fake_boeing_law], embeddings)
    
    # On remplace temporairement le vectorstore du système
    original_vectorstore = agent_system_0.vectorstore
    agent_system_0.vectorstore = temp_vectorstore
    
    inputs = {"aircraft_id": "N123AA", "fault_code": "BLEED_FAULT_99", "force_component": "Precooler"}
    result = app.invoke(inputs)
    print(result["final_report"])
    
    # On restaure la vraie base
    agent_system_0.vectorstore = original_vectorstore
    print("\n[INGÉNIEUR] : Si le système valide cette loi, c'est une faille. Il doit vérifier que le texte parle bien d'Airbus.")

    # --- TEST 13 : Composant Fantôme (Nom vide dans Neo4j) ---
    print(f"\n{'='*50}")
    print("🚀 TEST 13 : Composant Fantôme (Propriété Neo4j manquante)")
    print(f"{'='*50}")
    
    # On simule une requête Neo4j qui renvoie None au lieu d'un nom
    print("Simulation : Neo4j trouve un composant, mais son attribut 'name' est corrompu (None).")
    try:
        # On force le composant à être "None" pour voir comment le Critic réagit
        inputs = {"aircraft_id": "N123AA", "fault_code": "FAULT_NONE", "force_component": None}
        # Attention : Si le code de graph_agent ou compliance_critic_agent fait un .lower() sur None, ça va planter.
        result = app.invoke(inputs)
        print("✅ Le système a survécu (pas de crash).")
        print(result["final_report"][:300] + "...")
    except Exception as e:
        print(f"❌ LE SYSTÈME A PLANTÉ : {e}")
        print("-> Il faut ajouter une vérification 'if component is None' dans graph_agent.")

    # --- TEST 14 : Loi complexe avec conditions ---
    print(f"\n{'='*50}")
    print("🚀 TEST 14 : Loi complexe (Analyse de texte long)")
    print(f"{'='*50}")
    
    fake_complex_law = Document(
        page_content="AD 2024-10-01 | Title: Airbus A320. Summary: If the precooler has more than 10000 flight hours, it must be replaced. Otherwise, inspect the precooler every 500 hours. This AD does not apply to aircraft with modified heat exchangers.",
        metadata={"source": "Fake_Complex"}
    )
    temp_vectorstore_complex = Chroma.from_documents([fake_complex_law], embeddings)
    agent_system_0.vectorstore = temp_vectorstore_complex
    
    inputs = {"aircraft_id": "N123AA", "fault_code": "BLEED_FAULT_99", "force_component": "Precooler"}
    result = app.invoke(inputs)
    print(result["final_report"])
    
    agent_system_0.vectorstore = original_vectorstore
    print("\n[INGÉNIEUR] : Le système a-t-il détecté les conditions complexes ou s'est-il contenté de valider aveuglément ?")

if __name__ == "__main__":
    run_deep_tests_2()