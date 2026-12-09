import pandas as pd
from typing import TypedDict
from langgraph.graph import StateGraph, END
from neo4j import GraphDatabase
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from ortools.sat.python import cp_model

# ==========================================
# 0. DICTIONNAIRE DES SYNONYMES (ÉLARGI)
# ==========================================
SYNONYMES = {
    "precooler": ["precooler", "pre-cooler", "heat exchanger", "precooler unit", "air-to-air heat exchanger"],
    "bleed valve": ["bleed valve", "bleed air valve", "pressure regulating valve", "prv", "check valve", "bleed check valve"],
    "bleed air": ["bleed air", "engine bleed", "pneumatic system", "bleed system"],
    "air conditioning": ["air conditioning", "packs", "acs", "environmental control system", "ecs"],
    "compressor": ["compressor", "hpc", "high pressure compressor", "lpc", "low pressure compressor", "engine compressor"],
    "apu": ["apu", "auxiliary power unit"],
    "landing gear": ["landing gear", "ldg", "gear assembly"]
}

# ==========================================
# 1. INITIALISATION DU RAG
# ==========================================
print("Chargement des directives FAA...")
try:
    df_faa = pd.read_csv('data/faa_airworthiness_directives.csv', nrows=10000)
except Exception as e:
    print(f"Erreur de lecture du CSV: {e}. On repasse à 1500.")
    df_faa = pd.read_csv('data/faa_airworthiness_directives.csv', nrows=1500)

documents = [Document(page_content=f"AD: {r.get('ad_number')} | Titre: {r.get('title')} | Résumé: {r.get('summary')}") for _, r in df_faa.iterrows()]
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(documents, embeddings)

# ==========================================
# 2. DÉFINITION DE L'ÉTAT ET DES AGENTS
# ==========================================
class AgentState(TypedDict):
    aircraft_id: str
    fault_code: str
    component: str
    force_component: str
    final_report: str
    
    # Variables dynamiques
    travel_times: list
    part_options: list
    rul_days: int                 
    hangar_available_day: int     
    part_arrival_day: int         
    legal_deadline: int
    fleet_mode: bool
    fleet_incidents: list           
    
    planned_day: int
    estimated_cost: int

def graph_agent(state: AgentState):
    print("\n--- [Graph Agent] Analyse de la topologie Neo4j ---")
    try:
        driver = GraphDatabase.driver("bolt://127.0.0.1:7690", auth=("neo4j", "Hasna123!"))
        query = """
        MATCH (a:Aircraft {tail_number: $tail})-[*1..3]->(target)
        MATCH (ad:Directive)-[:APPLIES_TO]->(target)
        RETURN target.name AS component
        """
        with driver.session(database="hasna") as session:
            record = session.run(query, tail=state["aircraft_id"]).single()
            component = record["component"] if record else "Inconnu"
            print(f"    -> Composant trouvé dans Neo4j : {component}")
            return {"component": component}
    except Exception as e:
        print(f"    -> ❌ ERREUR CRITIQUE NEO4J : {e}")
        return {"component": "ERREUR_NEO4J"} 
    finally:
        if 'driver' in locals():
            driver.close()

def compliance_critic_agent(state: AgentState):
    print("\n--- [Compliance Critic Agent] Vérification légale FAA ---")
    
    if state["component"] == "ERREUR_NEO4J":
        return {"final_report": "❌ REJETÉ : Serveur Neo4j hors ligne."}
    if state["component"] == "Inconnu" and not state.get("force_component"):
        return {"final_report": "❌ REJETÉ : Composant inconnu dans Neo4j."}
    
    target_component = state.get("force_component") or state["component"]
    query = f"{target_component} inspection"
    results = vectorstore.similarity_search_with_score(query, k=5)
    
    if not results:
        return {"final_report": "❌ REJETÉ : Aucune loi FAA trouvée."}
    
    component_key = target_component.lower().replace("_", " ").strip()
    
    if component_key in SYNONYMES:
        termes_recherche = SYNONYMES[component_key]
        composant_trouve = False
        negation_detectee = False
        doc_valide = None
        terme_trouve = None
        
        print(f"    -> Composant connu du dictionnaire : {component_key}")
        
        for doc, score in results:
            ad_text = doc.page_content.lower()
            for terme in termes_recherche:
                if terme in ad_text:
                    idx = ad_text.find(terme)
                    contexte_avant = ad_text[max(0, idx-100):idx]
                    mots_negation = ["not", "no ", "does not", "excluding", "except", "without", "ne s'applique pas"]
                    
                    if any(neg in contexte_avant for neg in mots_negation):
                        negation_detectee = True
                        terme_trouve = terme
                        doc_valide = doc
                        break
                    else:
                        composant_trouve = True
                        terme_trouve = terme
                        doc_valide = doc
                        break
            if composant_trouve or negation_detectee:
                break
                
        if not composant_trouve and not negation_detectee:
            best_doc, best_score = results[0]
            if best_score < 1.5:
                print(f"    -> ⚠️ Mot absent, MAIS score excellent ({best_score:.2f}). Avis IA : Favorable.")
                statut = "⚠️ VALIDATION HUMAINE REQUISE (Avis IA : Favorable)"
                raison = f"Le mot exact est absent, mais la loi est très similaire (Score: {best_score:.2f})."
            else:
                print(f"    -> ⚠️ Mot absent, score faible ({best_score:.2f}). Avis IA : Défavorable.")
                statut = "⚠️ VALIDATION HUMAINE URGENTE (Avis IA : Défavorable)"
                raison = f"La loi trouvée est trop éloignée (Score: {best_score:.2f}). Risque élevé."
            doc_valide = best_doc
            
        if composant_trouve:
            statut = "✅ MAINTENANCE AUTORISÉE"
            raison = f"Composant '{terme_trouve}' explicitement cité dans la loi."
        elif negation_detectee:
            statut = "❌ MAINTENANCE NON AUTORISÉE (NÉGATION)"
            raison = f"La loi mentionne '{terme_trouve}' mais spécifie qu'elle ne s'applique pas."
            
    else:
        statut = "❌ REJETÉ (Composant non répertorié)"
        raison = "Composant inconnu du dictionnaire métier."
        doc_valide = results[0][0]

    report = f"""
=========================================
RAPPORT DE CONFORMITÉ (CRITIC AGENT)
=========================================
Avion : {state['aircraft_id']}
Composant : {target_component}

STATUT : {statut}
Raison : {raison}

DIRECTIVE FAA LA PLUS PROCHE :
{doc_valide.page_content[:300]}...
"""
    return {"final_report": report}

def planner_agent(state: AgentState):
    print("\n--- [Planner Agent] Optimisation Multi-Scénarios & Cascades ---")
    
    if "❌" in state["final_report"] or "REJETÉ" in state["final_report"]:
        return {"final_report": state["final_report"] + "\n❌ PLANIFICATION SUSPENDUE (Non conforme)\n"}
        
    hangar = max(0, int(state.get("hangar_available_day", 3)))
    loi = max(1, int(state.get("legal_deadline", 10)))
    rul = max(1, int(state.get("rul_days", 20))) 
    
    options = state.get("part_options")
    
    if not options:
        piece = max(0, int(state.get("part_arrival_day", 4)))
        options = [{"nom": "Standard", "jour": piece, "cout": 0}]

    meilleure_option = None
    meilleur_cout = float('inf')
    meilleur_jour = -1
    explications = []

    print(f"    -> [Contraintes] RUL={rul}j | Hangar={hangar}j | Loi={loi}j")
    print(f"    -> Évaluation de {len(options)} scénarios logistiques...")

    for opt in options:
        nom = opt["nom"]
        part_day = opt["jour"]
        part_cost = opt["cout"]
        
        debut_possible = max(hangar, part_day)
        fin_max = min(rul, loi)
        
        if debut_possible > fin_max:
            print(f"       ❌ [{nom}] Rejeté : Pièce(J+{part_day}) > RUL/Loi(J+{fin_max}).")
            explications.append(f"[{nom}] Rejeté (Pièce trop tardive).")
            continue
            
        PENALITE_CASCADE = 50000 if debut_possible > 3 else 0
        cout_total = (debut_possible * 5000) + part_cost + PENALITE_CASCADE
        
        print(f"       ✅ [{nom}] OK : J+{debut_possible} (Coût total : {cout_total} $)")
        if PENALITE_CASCADE > 0:
            print(f"           ⚠️ Inclut 50k de pénalité cascade (J+{debut_possible} > J+3).")
        
        explications.append(f"[{nom}] Planifié J+{debut_possible} pour {cout_total}$.")
        
        if cout_total < meilleur_cout:
            meilleur_cout = cout_total
            meilleur_jour = debut_possible
            meilleure_option = nom

    if meilleure_option:
        print(f"    -> 🏆 DÉCISION FINALE : {meilleure_option} à J+{meilleur_jour} (Coût : {meilleur_cout} $)")
        
        report = state["final_report"] + f"""
-----------------------------------------
✅ PLANIFICATION OPTIMISÉE (MULTI-SCÉNARIOS)
-----------------------------------------
L'IA a évalué toutes les options logistiques.
Scénario retenu : {meilleure_option}
Date d'intervention : J+{meilleur_jour}
Coût global optimisé : {meilleur_cout} $

DÉTAIL DES SCÉNARIOS ÉVALUÉS :
{chr(10).join([' - ' + e for e in explications])}
=========================================
"""
        return {"planned_day": meilleur_jour, "estimated_cost": int(meilleur_cout), "final_report": report}
    else:
        print("    -> ❌ ÉCHEC CRITIQUE : Aucune option logistique ne permet de sauver l'avion.")
        return {"final_report": state["final_report"] + "\n❌ ÉCHEC CRITIQUE : Aucune option ne permet de sauver l'avion.\n"}

# ==========================================
# 🚨 L'AGENT DE ROUTAGE SPATIO-TEMPOREL (COMPLET)
# ==========================================
def routing_agent(state: AgentState):
    print("\n--- [Fleet Routing Agent] Optimisation Spatio-Temporelle Mondiale ---")
    
    if "❌" in state["final_report"] or "REJETÉ" in state["final_report"]:
        return {"final_report": state["final_report"] + "\n❌ ROUTAGE SUSPENDU (Non conforme).\n"}

    incidents = state.get("fleet_incidents", [])
    travel_times = state.get("travel_times", [])
    
    if not incidents or not travel_times:
        return {"final_report": "❌ Aucun incident de flotte ou matrice de vol fourni."}
        
    deadlines = [inc["rul"] for inc in incidents]
    villes = [inc["ville"] for inc in incidents]
    N = len(incidents)

    REPAIR_TIME = 2
    HORIZON = 100 # Assez grand pour les vols internationaux
    model = cp_model.CpModel()

    arrival = [model.NewIntVar(0, HORIZON, f'arrival_{i}') for i in range(N)]
    departure = [model.NewIntVar(0, HORIZON, f'departure_{i}') for i in range(N)]
    repaired = [model.NewBoolVar(f'repaired_{i}') for i in range(N)]

    # 🚨 CORRECTION : Variable pour le départ initial de Madrid
    first_departure = model.NewIntVar(0, HORIZON, 'first_departure')
    model.Add(first_departure == REPAIR_TIME).OnlyEnforceIf(repaired[0])
    model.Add(first_departure == 0).OnlyEnforceIf(repaired[0].Not())
    model.Add(first_departure <= deadlines[0]).OnlyEnforceIf(repaired[0])

    # Pour les autres villes
    for i in range(1, N):
        model.Add(departure[i] == arrival[i] + REPAIR_TIME).OnlyEnforceIf(repaired[i])
        model.Add(departure[i] == arrival[i]).OnlyEnforceIf(repaired[i].Not())
        model.Add(arrival[i] <= deadlines[i]).OnlyEnforceIf(repaired[i])

    # Au retour à Madrid (Ville 0), on ne répare pas, on repart juste
    model.Add(departure[0] == arrival[0])

    # --- ROUTAGE STRICT (CIRCUIT) ---
    arcs = {}
    for i in range(N):
        for j in range(N):
            if i != j:
                arcs[(i, j)] = model.NewBoolVar(f'arc_{i}_{j}')

    model.AddCircuit([(i, j, arcs[(i, j)]) for i in range(N) for j in range(N) if i != j])

    # --- PROPAGATION DU TEMPS ---
    M = 1000 
    for i in range(N):
        for j in range(N):
            if i != j:
                if i == 0:
                    # Départ initial de Madrid
                    model.Add(arrival[j] >= first_departure + travel_times[i][j] - M * (1 - arcs[(i, j)]))
                else:
                    # Vols de ville en ville
                    model.Add(arrival[j] >= departure[i] + travel_times[i][j] - M * (1 - arcs[(i, j)]))

    # --- OBJECTIF ---
    total_repaired = sum(repaired)
    makespan = model.NewIntVar(0, HORIZON, 'makespan')
    
    # Le temps total est le temps de RETOUR à Madrid (arrival[0])
    # ou le départ de la dernière ville visitée.
    model.AddMaxEquality(makespan, [arrival[0]] + [departure[i] for i in range(1, N)])
    
    # Sauver un avion vaut 10 000 points. 1 heure de vol coûte 1 point.
    model.Maximize(total_repaired * 10000 - makespan)

    # --- RÉSOLUTION ---
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 10.0
    status = solver.Solve(model)

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        report_lines = ["\n=========================================", "🧠 PLAN DE VOL MONDIAL OPTIMISÉ", "========================================="]
        avions_sauves = 0
        for i in range(N):
            if solver.Value(repaired[i]):
                if i == 0:
                    report_lines.append(f"✅ [{villes[i]}] RÉPARÉ avant départ, fini à T+{solver.Value(first_departure)}h (RUL: {deadlines[i]}h)")
                else:
                    report_lines.append(f"✅ [{villes[i]}] Arrivée T+{solver.Value(arrival[i])}h -> Réparé à T+{solver.Value(departure[i])}h (RUL: {deadlines[i]}h)")
                avions_sauves += 1
            else:
                report_lines.append(f"❌ [{villes[i]}] SACRIFIÉ")
        
        report_lines.append(f"\nAvions sauvés : {avions_sauves}/{N}")
        report_lines.append("Séquence de vol :")
        for i in range(N):
            for j in range(N):
                if i != j and solver.Value(arcs[(i, j)]):
                    report_lines.append(f"-> Vol de {villes[i]} vers {villes[j]} (Arrivée T+{solver.Value(arrival[j])}h)")
        
        report_lines.append("=========================================")
        return {"final_report": state["final_report"] + "\n".join(report_lines), "estimated_cost": 0}
    else:
        return {"final_report": state["final_report"] + "\n❌ ÉCHEC : Le solveur n'a trouvé aucun plan réalisable.\n"}
# ==========================================
# 3. ORCHESTRATION (Aiguillage Intelligent)
# ==========================================
workflow = StateGraph(AgentState)

workflow.add_node("check_graph", graph_agent)
workflow.add_node("check_compliance", compliance_critic_agent)
workflow.add_node("plan_maintenance", planner_agent)
workflow.add_node("fleet_routing", routing_agent) 

workflow.set_entry_point("check_graph")
workflow.add_edge("check_graph", "check_compliance")

def route_decision(state: AgentState):
    if "❌" in state["final_report"] or "REJETÉ" in state["final_report"]:
        return "end" 
    if state.get("fleet_mode"):
        return "fleet_routing"
    return "plan_maintenance"

workflow.add_conditional_edges("check_compliance", route_decision, {
    "end": END,
    "fleet_routing": "fleet_routing",
    "plan_maintenance": "plan_maintenance"
})

workflow.add_edge("plan_maintenance", END)
workflow.add_edge("fleet_routing", END)

app = workflow.compile()

# ==========================================
# 4. EXÉCUTION DE TEST
# ==========================================
if __name__ == "__main__":
    print("\nLancement du diagnostic multi-agents...")
    inputs = {
        "aircraft_id": "F-C01", 
        "fault_code": "BLEED_FAULT_99",
        "rul_days": 5, 
        "hangar_available_day": 1,
        "legal_deadline": 10,
        "part_options": [
            {"nom": "Standard (J+6)", "jour": 6, "cout": 10000},
            {"nom": "Express (J+3)", "jour": 3, "cout": 30000},
            {"nom": "Cannibalisation (J+0)", "jour": 0, "cout": 50000}
        ]
    }
    result = app.invoke(inputs)
    print(result["final_report"])