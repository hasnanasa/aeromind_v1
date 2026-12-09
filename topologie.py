from neo4j import GraphDatabase

driver = GraphDatabase.driver("bolt://127.0.0.1:7690", auth=("neo4j", "Hasna123!"))

def voir_tout():
    with driver.session(database="hasna") as session:
        print("--- CONTENU DE LA BASE DE DONNÉES ---")
        
        # 1. Compter les nœuds et relations
        result = session.run("MATCH (n) RETURN count(n) as nb_noeuds")
        print(f"Nombre de nœuds (Nodes) : {result.single()['nb_noeuds']}")
        
        result = session.run("MATCH ()-[r]->() RETURN count(r) as nb_rel")
        print(f"Nombre de relations : {result.single()['nb_rel']}")
        print("-------------------------------------")

        # 2. Afficher la structure (Noeud 1 -> Relation -> Noeud 2)
        query = """
        MATCH (source)-[r]->(target)
        RETURN source.name AS source, labels(source)[0] AS type_source, 
               type(r) AS relation, 
               target.name AS target, labels(target)[0] AS type_target
        LIMIT 10
        """
        result = session.run(query)
        
        print("Topologie du graphe :")
        for record in result:
            print(f"[{record['type_source']}] {record['source']} --({record['relation']})--> [{record['type_target']}] {record['target']}")

voir_tout()
driver.close()