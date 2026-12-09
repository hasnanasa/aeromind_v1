import agent_system_0
from agent_system_0 import app
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

def run_combined_test(nom_scenario, component_to_test, rul_days, hangar_day, part_day, law_day, inject_fake_law=False):
    print(f"\n{'='*60}")
    print(f"🔥 COMBINED TEST : {nom_scenario}")
    print(f"{'='*60}")
    
    # 1. Préparation de l'environnement RAG
    if inject_fake_law:
        print("-> [SYSTEM] Injection d'une fausse loi avec NÉGATION...")
        fake_law = Document(page_content="AD 2099-99-99 | Title: Airbus A320. Summary: This directive does NOT apply to the precooler system.")
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        fake_vectorstore = Chroma.from_documents([fake_law], embeddings)
        
        # On remplace temporairement le vectorstore du système
        original_vs = agent_system_0.vectorstore
        agent_system_0.vectorstore = fake_vectorstore
    
    # 2. Injection des données dans le système Multi-Agent
    inputs = {
        "aircraft_id": "N123AA",
        "fault_code": "BLEED_FAULT_99",
        "force_component": component_to_test,
        "rul_days": rul_days,
        "hangar_available_day": hangar_day,
        "part_arrival_day": part_day,
        "legal_deadline": law_day
    }
    
    # 3. Exécution
    result = app.invoke(inputs)
    
    # 4. Restauration de la vraie base si on a triché
    if inject_fake_law:
        agent_system_0.vectorstore = original_vs
        
    # 5. Analyse du comportement
    rapport = result["final_report"]
    print("\n--- [RÉSULTAT DU SYSTÈME] ---")
    
    # On extrait la décision du RAG
    if "✅ MAINTENANCE AUTORISÉE" in rapport:
        print("RAG (Critic Agent) : ✅ MAINTENANCE AUTORISÉE.")
    elif "❌ MAINTENANCE NON AUTORISÉE" in rapport:
        print("RAG (Critic Agent) : ❌ NON AUTORISÉE (Négation).")
    elif "⚠️ REVUE HUMAINE" in rapport:
        print("RAG (Critic Agent) : ⚠️ REVUE HUMAINE REQUISE (Inconnu).")
        
    # On extrait la décision du Planner
    if "PLANIFICATION DE LA MAINTENANCE" in rapport:
        print("Planner (OR-Tools) : ✅ Planification effectuée.")
    elif "PLANIFICATION SUSPENDUE" in rapport:
        print("Planner (OR-Tools) : 🛑 Planification SUSPENDUE (Obéit au RAG).")
    elif "ÉCHEC DE PLANIFICATION" in rapport:
        print("Planner (OR-Tools) : ❌ ÉCHEC MATHÉMATIQUE (Conflit de contraintes).")

if __name__ == "__main__":
    
    # =================================================================
    # TEST 1 : Le RAG valide, et le Planner planifie (Cas normal)
    # =================================================================
    run_combined_test(
        nom_scenario="1. Tout va bien (RAG OK + Planner OK)",
        component_to_test="Precooler",
        rul_days=20, hangar_day=3, part_day=4, law_day=10,
        inject_fake_law=False
    )

    # =================================================================
    # TEST 2 : Le RAG détecte une négation (Loi piégée)
    # Le Planner DOIT s'arrêter, même si les maths disent que J+4 est possible.
    # =================================================================
    run_combined_test(
        nom_scenario="2. Piège de la négation (RAG dit NON, Planner doit s'arrêter)",
        component_to_test="Precooler",
        rul_days=20, hangar_day=3, part_day=4, law_day=10,
        inject_fake_law=True # On injecte la loi piégée
    )

    # =================================================================
    # TEST 3 : Le RAG ne connaît pas le composant (Warp Drive)
    # Le Planner DOIT s'arrêter, car on ne planifie pas une pièce inconnue.
    # =================================================================
    run_combined_test(
        nom_scenario="3. Composant inconnu (RAG demande Revue Humaine, Planner s'arrête)",
        component_to_test="Warp_Drive_System",
        rul_days=20, hangar_day=3, part_day=4, law_day=10,
        inject_fake_law=False
    )

    # =================================================================
    # TEST 4 : Le RAG valide, mais la logistique est impossible
    # Le RAG dit "Oui, c'est légal", mais le Planner doit dire "Non, le moteur meurt avant la pièce".
    # =================================================================
    run_combined_test(
        nom_scenario="4. Conflit Logistique (RAG OK, mais Planner impossible)",
        component_to_test="Precooler",
        rul_days=2, hangar_day=3, part_day=4, law_day=10, # Moteur meurt à J+2
        inject_fake_law=False
    )