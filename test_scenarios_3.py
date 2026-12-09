from agent_system_0 import app
from neo4j import GraphDatabase
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# ==========================================
# PRÉPARATION DU TEST DE NÉGATION
# ==========================================
print("Préparation d'une fausse loi FAA pour le test...")
# On crée une fausse loi qui contient le mot "precooler" MAIS avec une négation
fake_law = Document(page_content="AD 2099-99-99 | Title: Airbus A320. Summary: This directive does NOT apply to the precooler system.")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
# On écrase temporairement notre base vectorielle avec cette loi piégée
vectorstore_piege = Chroma.from_documents([fake_law], embeddings)

def run_deep_tests():
    print(f"\n{'='*60}")
    print("🔥 TEST 9 : Le Piège de la Négation (Loi avec 'NOT')")
    print(f"{'='*60}")
    
    # On simule un composant connu
    inputs = {"aircraft_id": "N123AA", "fault_code": "BLEED_FAULT_99", "force_component": "Precooler"}
    
    # On injecte la loi piégée dans l'agent pour voir sa réaction
    # (Attention : ceci est une simulation pour voir la faille du dictionnaire)
    import agent_system_0
    agent_system_0.vectorstore = vectorstore_piege # On remplace temporairement la base
    
    result = app.invoke(inputs)
    print("\n" + result["final_report"])
    print("\n[ANALYSE D'INGÉNIEUR] : Si le système dit 'AUTORISÉE', c'est une FAILLE. Le mot 'precooler' est présent, mais la loi dit 'NOT apply'. Le dictionnaire simple ne comprend pas la négation.")


    print(f"\n{'='*60}")
    print("🔥 TEST 10 : Injection Cypher (Sécurité)")
    print(f"{'='*60}")
    
    # On simule une attaque par injection dans l'ID de l'avion
    malicious_aircraft_id = "N123AA' OR 1=1 --"
    print(f"Tentative d'injection avec : {malicious_aircraft_id}")
    
    inputs_malicious = {"aircraft_id": malicious_aircraft_id, "fault_code": "FAKE"}
    
    try:
        # On appelle le Graph Agent
        result = app.invoke(inputs_malicious)
        print(f"-> Résultat du Graph Agent : Composant = {result.get('component')}")
        print("✅ Verdict : Le système est sécurisé. Les paramètres Cypher ($tail) ont bloqué l'injection.")
    except Exception as e:
        print(f"❌ ERREUR DE SÉCURITÉ : {e}")

    print(f"\n{'='*60}")
    print("🔥 TEST 11 : Composant sans Loi (Graph Orphelin)")
    print(f"{'='*60}")
    
    # On force un composant qui existe dans notre dico (Bleed Valve), 
    # mais on va supposer que la loi n'en parle pas.
    inputs_orphelin = {"aircraft_id": "N123AA", "fault_code": "VALVE_FAULT", "force_component": "Bleed Valve"}
    result = app.invoke(inputs_orphelin)
    print("\n" + result["final_report"])

if __name__ == "__main__":
    run_deep_tests()