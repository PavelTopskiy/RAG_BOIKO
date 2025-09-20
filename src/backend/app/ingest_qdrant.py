import os
import pandas as pd
import requests
from openai import OpenAI
from uuid import uuid4
from dotenv import load_dotenv
from neo4j import GraphDatabase

# ================== ENV ==================
load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = "rental_data"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASS = os.getenv("NEO4J_PASS", "test12345")

client = OpenAI(api_key=OPENAI_API_KEY)
neo_driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))


# ================== HELPERS ==================
def safe_int(x):
    try:
        return int(float(x))
    except (ValueError, TypeError):
        return None


def safe_float(x):
    try:
        return float(x)
    except (ValueError, TypeError):
        return None


# ================== CREATE COLLECTION ==================
def create_collection():
    r = requests.put(f"{QDRANT_URL}/collections/{COLLECTION_NAME}", json={
        "vectors": {
            "size": 1536,
            "distance": "Cosine"
        }
    })
    print(r.json())
    if r.status_code not in [200, 409]:
        print("Collection creation failed:", r.text)


# ================== INGEST ==================
def ingest():
    csv_path = "sample_data/apartments_for_rent_classified_100K.csv"

    try:
        df = pd.read_csv(csv_path, delimiter=";", encoding="utf-8", low_memory=False)
    except UnicodeDecodeError:
        print("⚠️ utf-8 не подошёл, пробуем latin-1...")
        df = pd.read_csv(csv_path, delimiter=";", encoding="latin-1", low_memory=False)

    points = []
    neo_queries = []

    for _, row in df.head(500).iterrows():
        text = f"State: {row['state']}, City: {row['cityname']}, Price: {row['price']}, Address: {row['address']}, Beds: {row['bedrooms']}, Baths: {row['bathrooms']}"

        embedding = client.embeddings.create(
            input=text,
            model="text-embedding-3-small"
        ).data[0].embedding

        property_id = str(uuid4())
        payload = {
            "property_id": property_id,
            "text": text,
            "state": str(row["state"]) if pd.notna(row["state"]) else None,
            "cityname": str(row["cityname"]) if pd.notna(row["cityname"]) else None,
            "price": safe_float(row["price"]),
            "address": str(row["address"]) if pd.notna(row["address"]) else None,
            "bedrooms": safe_int(row["bedrooms"]),
            "bathrooms": safe_int(row["bathrooms"]),
            "latitude": safe_float(row["latitude"]),
            "longitude": safe_float(row["longitude"]),
        }
        payload = {k: v for k, v in payload.items() if v is not None}

        # Для Qdrant
        points.append({"id": property_id, "vector": embedding, "payload": payload})

        # Для Neo4j
        neo_queries.append({
            "id": property_id,
            "address": payload.get("address"),
            "price": payload.get("price"),
            "beds": payload.get("bedrooms"),
            "baths": payload.get("bathrooms"),
            "state": payload.get("state"),
            "city": payload.get("cityname"),
            "lat": payload.get("latitude"),
            "lon": payload.get("longitude"),
        })

    # --- Qdrant ---
    resp = requests.put(
        f"{QDRANT_URL}/collections/{COLLECTION_NAME}/points?wait=true",
        json={"points": points}
    )
    print(f"Ingested {len(points)} records to Qdrant, status={resp.status_code}")

    # --- Neo4j ---
    with neo_driver.session() as s:
        for p in neo_queries:
            s.run(
                """
                MERGE (prop:Property {id: $id})
                SET prop.address = $address,
                    prop.price   = $price,
                    prop.beds    = $beds,
                    prop.baths   = $baths,
                    prop.state   = $state,
                    prop.city    = $city,
                    prop.latitude  = $lat,
                    prop.longitude = $lon,
                    prop.location  = point({latitude:$lat, longitude:$lon})
                """,
                **p
            )
    print(f"Ingested {len(neo_queries)} records to Neo4j")


# ================== MAIN ==================
if __name__ == "__main__":
    print("Starting ingest...")
    create_collection()
    ingest()
    print("Done")
