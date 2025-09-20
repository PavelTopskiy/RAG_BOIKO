import os
import requests
from dotenv import load_dotenv
from neo4j import GraphDatabase

# ================== ENV ==================
load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = "rental_data"

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASS = os.getenv("NEO4J_PASS", "test12345")


# ================== RESET QDRANT ==================
def reset_qdrant():
    r = requests.delete(f"{QDRANT_URL}/collections/{COLLECTION_NAME}")
    print("Qdrant reset:", r.status_code, r.text)


# ================== RESET NEO4J ==================
def reset_neo4j():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
    with driver.session() as s:
        s.run("MATCH (p:Property) DETACH DELETE p")
    print("Neo4j reset: removed all Property nodes")


# ================== MAIN ==================
if __name__ == "__main__":
    print("Resetting Qdrant + Neo4j...")
    reset_qdrant()
    reset_neo4j()
    print("Done ✅")
