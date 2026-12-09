from neo4j import GraphDatabase

driver = GraphDatabase.driver("bolt://127.0.0.1:7690", auth=("neo4j", "Hasna123!"))

# Création d'une flotte très diversifiée
fleet = [
    ("F-A01", "A320", "Precooler"), ("F-A02", "A320", "Precooler"),
    ("F-B01", "A321", "Bleed Valve"), ("F-B02", "A321", "Bleed Valve"),
    ("F-C01", "B737", "Compressor"), ("F-C02", "B737", "Compressor"),
    ("F-D01", "A350", "Air Conditioning"), ("F-D02", "A350", "Air Conditioning"),
    ("F-E01", "A220", "APU"), ("F-E02", "A220", "APU"),
    ("F-F01", "B787", "Landing Gear"), ("F-F02", "B787", "Landing Gear"),
    ("F-G01", "A330", "Precooler"), ("F-G02", "A330", "Precooler"),
    ("F-H01", "A321", "Compressor"), ("F-H02", "A321", "Compressor"),
    ("F-I01", "B737", "Bleed Valve"), ("F-I02", "B737", "Bleed Valve"),
    ("F-J01", "A320", "APU"), ("F-J02", "A320", "APU")
]

with driver.session(database="hasna") as session:
    session.run("MATCH (n) DETACH DELETE n")
    print("Base nettoyée. Injection de 20 avions...")
    for tail, model, comp in fleet:
        session.run("""
        CREATE (a:Aircraft {tail_number: $tail, model: $model})
        CREATE (s:System {name: "System"})
        CREATE (c:Component {name: $comp})
        CREATE (ad:Directive {id: "FAA-AD", description: "Inspect " + $comp})
        CREATE (a)-[:HAS_SYSTEM]->(s)
        CREATE (s)-[:HAS_COMPONENT]->(c)
        CREATE (ad)-[:APPLIES_TO]->(c)
        """, tail=tail, model=model, comp=comp)
    print("✅ Flotte de 20 avions injectée !")

driver.close()