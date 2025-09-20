import os
import math
import pandas as pd
from neo4j import GraphDatabase
from dotenv import load_dotenv

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687")  # <-- IPv4 по умолчанию
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "test12345")

CSV_PATH = os.getenv("NEO4J_CSV", "sample_data/apartments_for_rent_classified_100K.csv")
BATCH_SIZE = int(os.getenv("NEO4J_BATCH_SIZE", "1000"))

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

CREATE_INDEXES = """
CREATE CONSTRAINT property_id IF NOT EXISTS FOR (p:Property) REQUIRE p.id IS UNIQUE;
CREATE INDEX property_state IF NOT EXISTS FOR (p:Property) ON (p.state);
CREATE POINT INDEX property_geo IF NOT EXISTS FOR (p:Property) ON (p.location);
CREATE INDEX city_name_state IF NOT EXISTS FOR (c:City) ON (c.name, c.state);
"""

UPSERT_BATCH = """
UNWIND $rows AS row
WITH row
WHERE row.id IS NOT NULL AND row.lat IS NOT NULL AND row.lon IS NOT NULL

MERGE (s:State {code: row.state})
MERGE (c:City {name: row.city, state: row.state})-[:IN_STATE]->(s)

MERGE (p:Property {id: row.id})
SET p.address   = row.address,
    p.city      = row.city,
    p.state     = row.state,
    p.beds      = row.beds,
    p.baths     = row.baths,
    p.sqft      = row.sqft,
    p.price     = row.price,
    p.title     = row.title,
    p.body      = row.body,
    p.location  = point({latitude: row.lat, longitude: row.lon})

MERGE (p)-[:LOCATED_IN]->(c);
"""

def ensure_indexes():
    with driver.session() as s:
        for stmt in [q.strip() for q in CREATE_INDEXES.strip().split(";") if q.strip()]:
            s.run(stmt)

def to_num(series):
    # Жёстко конвертим в число, мусор -> NaN
    return pd.to_numeric(series, errors="coerce")

def load_properties(csv_path=CSV_PATH):
    usecols = [
        "id","address","cityname","state","latitude","longitude",
        "bedrooms","bathrooms","square_feet","price","title","body"
    ]
    df = pd.read_csv(
        csv_path,
        sep=";",
        encoding="latin-1",
        usecols=usecols,
        on_bad_lines="skip",
        engine="python"
    )

    # Переименуем
    df = df.rename(columns={
        "cityname": "city",
        "latitude": "lat",
        "longitude": "lon",
        "bedrooms": "beds",
        "bathrooms": "baths",
        "square_feet": "sqft",
    })

    # Очистка числовых колонок (мусор -> NaN)
    for col in ["beds","baths","sqft","price","lat","lon"]:
        df[col] = to_num(df[col])

    # Строковые — просто в str (NaN -> "")
    for col in ["id","address","city","state","title","body"]:
        df[col] = df[col].astype(str).fillna("")

    total = len(df)
    print(f"Read {total} rows from {csv_path}")

    # --- ВАЖНО: проверяем коннект заранее, чтобы не крутить CSV даром ---
    driver.verify_connectivity()
    ensure_indexes()

    with driver.session() as session:
        batches = math.ceil(total / BATCH_SIZE)
        for i in range(batches):
            chunk = df.iloc[i*BATCH_SIZE:(i+1)*BATCH_SIZE]
            # Превращаем NaN в None для Neo4j
            rows = [
                dict(
                    id=r.id if r.id else None,
                    address=r.address or "",
                    city=r.city or "",
                    state=r.state or "",
                    beds=(None if pd.isna(r.beds) else int(r.beds)),
                    baths=(None if pd.isna(r.baths) else float(r.baths) if not float(r.baths).is_integer() else int(r.baths)),
                    sqft=(None if pd.isna(r.sqft) else int(r.sqft)),
                    price=(None if pd.isna(r.price) else int(r.price)),
                    title=r.title or "",
                    body=r.body or "",
                    lat=(None if pd.isna(r.lat) else float(r.lat)),
                    lon=(None if pd.isna(r.lon) else float(r.lon)),
                )
                for r in chunk.itertuples(index=False)
            ]
            session.run(UPSERT_BATCH, rows=rows)
            print(f"Batch {i+1}/{batches} inserted ({len(rows)} rows)")

if __name__ == "__main__":
    load_properties()
