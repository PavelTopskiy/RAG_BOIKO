from neo4j import GraphDatabase

uri = "bolt://127.0.0.1:7687"   # или тот порт, который ты пробросил
user = "neo4j"
password = "test12345"

driver = GraphDatabase.driver(uri, auth=(user, password))
driver.verify_connectivity()
print("✅ Connected to Neo4j")
