from neo4j import GraphDatabase

driver = GraphDatabase.driver("bolt://127.0.0.1:7690", auth=("neo4j", "Hasna123!"))

fleet_data = [
    ("F-AAAA", "A320", "Precooler"),
    ("F-BBBB", "A321", "Bleed Valve"),
    ("F-CCCC", "B737", "Compressor"),
    ("F-DDDD", "A320", "Precooler"),
    ("F-EEEE", "A321", "Bleed Valve"),
    ("F-FFFF", "A330", "Air Conditioning"),
    ("F-GGGG", "A320", "Precooler"),
    ("F-HHHH", "B737", "Compressor"),
    ("F-IIII", "A321", "Bleed Valve"),
    ("F-JJJJ", "A330", "Air Conditioning")
]

with driver.session(database="hasna") as session:
    # On nettoie la base pour repartir sur de bonnes bases
    session.run("MATCH (n) DETACH DELETE n")
    print("Base de données nettoyée. Création de la flotte de 10 avions...")
    
    for tail, model, component in fleet_data:
        query = """
        CREATE (a:Aircraft {tail_number: $tail, model: $model})
        CREATE (s:System {name: "Bleed Air", ata: "36"})
        CREATE (c:Component {name: $component})
        CREATE (ad:Directive {id: "FAA-AD-01", description: "Inspect " + $component})
        
        CREATE (a)-[:HAS_SYSTEM]->(s)
        CREATE (s)-[:HAS_COMPONENT]->(c)
        CREATE (ad)-[:APPLIES_TO]->(c)
        """
        session.run(query, tail=tail, model=model, component=component)
        print(f"  -> Avion {tail} ({model}) ajouté avec le composant {component}")

driver.close()
print("✅ Flotte de 10 avions injectée avec succès !")