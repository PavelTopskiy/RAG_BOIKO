from __future__ import annotations

import os
import requests
from typing import List, Tuple

from dotenv import load_dotenv
from openai import OpenAI
from neo4j import GraphDatabase

load_dotenv()

# ========= Config =========
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "rental_data")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set")

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "test12345")

client = OpenAI(api_key=OPENAI_API_KEY)
neo_driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

_QDRANT_TIMEOUT = 30  # seconds

# ========= Embeddings =========
def get_embedding(text: str) -> List[float]:
    """
    Получить эмбеддинг запроса для семантического поиска в Qdrant.
    """
    resp = client.embeddings.create(
        input=text,
        model="text-embedding-3-small",
    )
    return resp.data[0].embedding

# ========= Qdrant Retrievers =========
def retrieve_ids_qdrant(query: str, k: int = 10) -> List[Tuple[str, float]]:
    """
    Возвращает top-k из Qdrant как список кортежей (id, score).
    id приводится к строке.
    """
    vector = get_embedding(query)
    payload = {
        "vector": vector,
        "limit": int(k),
        "with_payload": False,
        "with_vector": False,
    }
    r = requests.post(
        f"{QDRANT_URL}/collections/{COLLECTION_NAME}/points/search",
        json=payload,
        timeout=_QDRANT_TIMEOUT,
    )
    r.raise_for_status()
    hits = r.json().get("result", []) or []

    out: List[Tuple[str, float]] = []
    for h in hits:
        pid = h.get("id")
        if pid is None:
            continue
        out.append((str(pid), float(h.get("score", 0.0))))
    return out

def retrieve_texts_qdrant(query: str, k: int = 3, text_key: str = "text") -> List[str]:
    """
    Возвращает top-k текстов из payload[text_key] для RAG/генерации/оценки (RAGAS).
    """
    vector = get_embedding(query)
    payload = {
        "vector": vector,
        "limit": int(k),
        "with_payload": True,
        "with_vector": False,
    }
    r = requests.post(
        f"{QDRANT_URL}/collections/{COLLECTION_NAME}/points/search",
        json=payload,
        timeout=_QDRANT_TIMEOUT,
    )
    r.raise_for_status()
    hits = r.json().get("result", []) or []

    docs: List[str] = []
    for h in hits:
        pl = h.get("payload") or {}
        val = pl.get(text_key)
        if isinstance(val, str):
            docs.append(val)
    return docs

def retrieve_points_qdrant(query: str, k: int = 10) -> List[dict]:
    """
    Возвращает сырые объекты result из Qdrant (для отладки схемы payload).
    """
    vector = get_embedding(query)
    payload = {
        "vector": vector,
        "limit": int(k),
        "with_payload": True,
        "with_vector": False,
    }
    r = requests.post(
        f"{QDRANT_URL}/collections/{COLLECTION_NAME}/points/search",
        json=payload,
        timeout=_QDRANT_TIMEOUT,
    )
    r.raise_for_status()
    return r.json().get("result", []) or []

# ========= Neo4j Filter =========
def filter_with_neo4j(ids, state, max_price, min_beds, origin, radius_m):
    q = """
    WITH $ids AS ids,
         CASE WHEN $lat IS NULL OR $lon IS NULL 
              THEN NULL 
              ELSE point({latitude:$lat, longitude:$lon}) 
         END AS origin
    MATCH (p:Property)
    WHERE p.id IN ids
      AND ($state IS NULL OR toUpper(p.state) = toUpper($state))
      AND (p.price IS NULL OR p.price <= $max_price)
      AND (p.beds IS NULL OR p.beds >= $min_beds)
      AND (
            origin IS NULL OR p.location IS NULL 
            OR point.distance(p.location, origin) <= $radius_m
          )
    RETURN p.id AS id, p.address AS address, p.city AS city, p.state AS state,
           p.price AS price, p.beds AS beds, p.baths AS baths,
           CASE WHEN origin IS NULL OR p.location IS NULL 
                THEN NULL 
                ELSE round(point.distance(p.location, origin)) 
           END AS meters
    ORDER BY price ASC
    LIMIT 20
    """
    with neo_driver.session() as s:
        return s.run(
            q,
            ids=ids,
            state=state,
            max_price=max_price,
            min_beds=min_beds,
            lat=origin[0] if origin else None,
            lon=origin[1] if origin else None,
            radius_m=radius_m
        ).data()


# ========= Generation (plain Qdrant) =========
def query_qdrant(query: str, k: int = 3, text_key: str = "text") -> str:
    """
    Генерация ответа LLM на основе top-k контекстов из Qdrant.
    """
    documents = retrieve_texts_qdrant(query, k=k, text_key=text_key)
    context = "\n".join(documents) if documents else "No relevant context found."

    completion = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant that answers questions about rental properties.",
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}",
            },
        ],
    )
    return completion.choices[0].message.content

# ========= Generation (Qdrant → Neo4j) =========
def query_qdrant_graph(
    query: str,
    k: int = 200,                # сколько кандидатов брать из Qdrant
    state: str = "CA",
    max_price: int = 2000,
    min_beds: int = 2,
    origin: tuple[float, float] = (34.05, -118.25),
    radius_m: int = 15000,
    debug: bool = False,         # если True — вернёт контекст вместо вызова LLM
) -> dict:
    """
    End-to-end: Qdrant (semantic) → Neo4j (filters/geo) → LLM.
    1) Семантический поиск в Qdrant
    2) Склейка ID: payload.property_id → fallback по адресу/городу/штату
    3) Фильтрация в Neo4j (state/price/beds/geo) или graph-only fallback
    4) Генерация ответа
    """
    # --- 1) Qdrant: семантический поиск ---
    vector = get_embedding(query)
    payload = {
        "vector": vector,
        "limit": int(k),
        "with_payload": True,
        "with_vector": False,
    }
    try:
        r = requests.post(
            f"{QDRANT_URL}/collections/{COLLECTION_NAME}/points/search",
            json=payload,
            timeout=_QDRANT_TIMEOUT,
        )
        r.raise_for_status()
    except requests.RequestException as e:
        return {"results": [], "answer": f"Qdrant error: {e}"}

    hits = r.json().get("result", []) or []
    payloads = [(h.get("payload") or {}) for h in hits]

    # --- 2a) нормальный путь: берём property_id из payload ---
    ids: list[str] = [str(p["property_id"]) for p in payloads if p.get("property_id")]

    # --- 2b) фоллбэк: резолвим Property.id по адресу/городу/штату (нормализовано) ---
    if not ids and payloads:
        resolved_ids: list[str] = []
        try:
            with neo_driver.session() as s:
                for p in payloads:
                    addr = p.get("address")
                    city = p.get("cityname") or p.get("city")
                    st   = p.get("state")
                    if not (addr and city and st):
                        continue
                    rec = s.run(
                        """
                        MATCH (p:Property)
                        WHERE toLower(trim(p.address)) = toLower(trim($address))
                          AND toLower(trim(p.city))    = toLower(trim($city))
                          AND toLower(trim(p.state))   = toLower(trim($state))
                        RETURN p.id AS id
                        LIMIT 1
                        """,
                        address=str(addr), city=str(city), state=str(st)
                    ).single()
                    if rec and rec["id"]:
                        resolved_ids.append(str(rec["id"]))
        except Exception as e:
            return {"results": [], "answer": f"Neo4j resolve error: {e}"}
        ids = resolved_ids

    # --- 2c) если ids пусты — graph-only fallback (чтобы всё равно что-то вернуть) ---
    graph_only_results = None
    if not ids:
        try:
            with neo_driver.session() as s:
                # 2c.1 Сначала пробуем нормальный гео-поиск (если есть location)
                graph_only_results = s.run(
                    """
                    WITH point({latitude:$lat, longitude:$lon}) AS origin
                        MATCH (p:Property)
                    WHERE p.location IS NOT NULL
                      AND toUpper(p.state) = toUpper($state)
                      AND (p.price IS NULL
                       OR p.price <= $max_price)
                      AND (p.beds IS NULL
                       OR p.beds >= $min_beds)
                      AND point.distance(p.location
                        , origin) <= $radius_m
                        RETURN p.id AS id
                        , p.address AS address
                        , p.price AS price
                        , p.beds AS beds
                        , p.baths AS baths
                        , round(point.distance(p.location
                        , origin)) AS meters
                    ORDER BY point.distance(p.location, origin) ASC, price ASC
                        LIMIT 20
                    """,
                    state=state, max_price=max_price, min_beds=min_beds,
                    lat=origin[0], lon=origin[1], radius_m=radius_m
                ).data()

                # 2c.2 Если ничего не нашли (часто из-за отсутствия location), пробуем по городам-окрестностям Леандера
                if not graph_only_results:
                    nearby_cities = [
                        "Leander", "Cedar Park", "Round Rock",
                        "Georgetown", "Austin", "Pflugerville",
                        "Liberty Hill", "Lago Vista", "Brushy Creek"
                    ]
                    graph_only_results = s.run(
                        """
                        MATCH (p:Property)
                        WHERE toUpper(p.state) = toUpper($state)
                          AND (p.price IS NULL OR p.price <= $max_price)
                          AND (p.beds  IS NULL OR p.beds  >= $min_beds)
                          AND toLower(p.city) IN $cities
                        RETURN p.id AS id, p.address AS address, p.price AS price,
                               p.beds AS beds, p.baths AS baths,
                               NULL AS meters
                        ORDER BY price ASC
                        LIMIT 20
                        """,
                        state=state,
                        max_price=max_price,
                        min_beds=min_beds,
                        cities=[c.lower() for c in nearby_cities],
                    ).data()
        except Exception as e:
            return {"results": [], "answer": f"Neo4j graph-only error: {e}"}

    # --- 3) фильтрация в Neo4j ---
    try:
        if graph_only_results is not None:
            filtered = graph_only_results
        else:
            filtered = filter_with_neo4j(
                ids=ids,
                state=state,
                max_price=max_price,
                min_beds=min_beds,
                origin=origin,
                radius_m=radius_m
            )
    except Exception as e:
        return {"results": [], "answer": f"Neo4j filter error: {e}"}

    # --- 4) формируем контекст и (опц.) генерим ответ ---
    if filtered:
        context = "\n".join(
            f"{f['address']} — {f.get('beds','?')}bd/{f.get('baths','?')}ba, "
            f"${f.get('price','?')}, ~{f.get('meters','?')}m"
            for f in filtered
        )
    else:
        context = "No matching properties."

    if debug:
        return {
            "results": filtered,
            "answer": context,
            "matched_ids": ids
        }

    completion = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are a helpful assistant about rental properties."},
            {"role": "user", "content": f"User query: {query}\n\nMatched properties:\n{context}\n\nProvide a concise recommendation and top options."},
        ],
    )
    answer = completion.choices[0].message.content
    return {"results": filtered, "answer": answer, "matched_ids": ids}

