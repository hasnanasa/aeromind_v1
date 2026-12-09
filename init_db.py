from neo4j import GraphDatabase

def setup_database():
    print("--- Connexion au moteur Neo4j ---")
    # Utilisation de vos identifiants
    driver = GraphDatabase.driver("bolt://127.0.0.1:7690", auth=("neo4j", "Hasna123!"))
    
    try:
        driver.verify_connectivity()
        print("[OK] Connecté au moteur !")
    except Exception as e:
        print(f"[ERREUR] Impossible de se connecter : {e}")
        return

    print("\n--- Injection du Graphe dans la base 'hasna' ---")
    # On précise bien database="hasna"
    with driver.session(database="hasna") as session:
        query = """
        CREATE (a:Aircraft {tail_number: "N123AA", model: "A320"})
        CREATE (s1:System {name: "Bleed Air", ata: "36"})
        CREATE (s2:System {name: "Air Conditioning", ata: "21"})
        CREATE (c1:Component {name: "Precooler", id: "P-8891"})
        CREATE (c2:Component {name: "Bleed Valve", id: "V-102"})
        CREATE (ad:Directive {id: "FAA-2023-14-01", description: "Inspect Precooler for cracks within 200 cycles"})
        CREATE (a)-[:HAS_SYSTEM]->(s1)
        CREATE (s1)-[:HAS_COMPONENT]->(c1)
        CREATE (s1)-[:HAS_COMPONENT]->(c2)
        CREATE (s1)-[:AFFECTS]->(s2)
        CREATE (ad)-[:APPLIES_TO]->(c1)
        """
        try:
            session.run(query)
            print("[OK] Graphe de l'avion (A320 + Moteur) injecté avec succès !")
        except Exception as e:
            print(f"[ERREUR] Injection du graphe : {e}")

    driver.close()
    print("\n=== INITIALISATION TERMINÉE ===")

# C'est ici qu'on appelle la fonction
if __name__ == "__main__":
    setup_database()