# src/backend/app/api/rag_hybrid.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
import os

# будем использовать существующий драйвер Neo4j из твоего utils
from app.utils import neo_driver

router = APIRouter()

# ---------- Request model ----------
class HybridQuery(BaseModel):
    query: str = Field(..., description="Пользовательский запрос")
    k: int = Field(200, ge=1, le=500, description="Сколько кандидатов брать из Qdrant")
    state: str = Field("TX")
    max_price: int = Field(3000, ge=0)
    min_beds: int = Field(1, ge=0)
    lat: float = Field(30.5780, description="origin latitude")
    lon: float = Field(-97.8531, description="origin longitude")
    radius_m: int = Field(50000, ge=0)

# ---------- Soft imports for LangChain/Qdrant/OpenAI ----------
ENABLED = True
_ERR = None
try:
    from qdrant_client import QdrantClient
    from langchain_openai import OpenAIEmbeddings, ChatOpenAI
    from langchain_community.vectorstores import Qdrant as LCQdrant
    from langchain_core.prompts import ChatPromptTemplate
except Exception as e:
    ENABLED = False
    _ERR = e

# ---------- Build pipeline if possible ----------
if ENABLED:
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    if not OPENAI_API_KEY:
        ENABLED = False
        _ERR = RuntimeError("OPENAI_API_KEY is not set")

if ENABLED:
    QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
    QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "rental_data")

    emb = OpenAIEmbeddings(model="text-embedding-3-small", api_key=OPENAI_API_KEY)
    _qdr_client = QdrantClient(url=QDRANT_URL)

    # Важно: content_payload_key="text" должен соответствовать ключу в твоём payload
    vs = LCQdrant(
        client=_qdr_client,
        collection_name=QDRANT_COLLECTION,
        embeddings=emb,
        content_payload_key="text",
    )
    llm = ChatOpenAI(model="gpt-4o", temperature=0, api_key=OPENAI_API_KEY)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant for rental property search. Use the context to answer briefly and concretely."),
        ("human", "Question: {question}\n\nContext:\n{context}")
    ])

def _neo4j_filter(ids, state, max_price, min_beds, origin, radius_m):
    """
    Фильтрация кандидатов в Neo4j с сортировкой: ближе → дешевле.
    ids: список строк Property.id (из Neo4j/CSV), НЕ UUID из Qdrant.
    """
    if not ids:
        return []
    cypher = """
    WITH $ids AS ids, point({latitude:$lat, longitude:$lon}) AS origin
    MATCH (p:Property)
    WHERE p.id IN ids
      AND p.state = $state
      AND (p.price IS NULL OR p.price <= $max_price)
      AND (p.beds  IS NULL OR p.beds  >= $min_beds)
      AND point.distance(p.location, origin) <= $radius_m
    RETURN p.id AS id, p.address AS address, p.city AS city, p.state AS state,
           p.price AS price, p.beds AS beds, p.baths AS baths,
           round(point.distance(p.location, origin)) AS meters
    ORDER BY point.distance(p.location, origin) ASC, price ASC
    LIMIT 20
    """
    with neo_driver.session() as s:
        return s.run(
            cypher,
            ids=ids, state=state, max_price=max_price, min_beds=min_beds,
            lat=origin[0], lon=origin[1], radius_m=radius_m
        ).data()

def _resolve_ids_from_docs(docs):
    """
    Извлечь Property.id из метаданных документов LangChain.
    Предпочитаем metadata['property_id'], иначе fallback по адресу/городу/штату.
    """
    ids = []
    fallbacks = []  # (address, cityname, state)
    for d in docs or []:
        md = getattr(d, "metadata", {}) or {}
        pid = md.get("property_id")
        if pid:
            ids.append(str(pid))
        else:
            addr = md.get("address") or md.get("addr") or md.get("street")
            city = md.get("cityname") or md.get("city")
            st   = md.get("state")
            if addr and city and st:
                fallbacks.append((str(addr), str(city), str(st)))

    if ids:
        return ids

    # fallback: нормализованный матч в Neo4j
    resolved = []
    if fallbacks:
        with neo_driver.session() as s:
            for addr, city, st in fallbacks:
                rec = s.run(
                    """
                    MATCH (p:Property)
                    WHERE toLower(trim(p.address)) = toLower(trim($address))
                      AND toLower(trim(p.city))    = toLower(trim($city))
                      AND toLower(trim(p.state))   = toLower(trim($state))
                    RETURN p.id AS id LIMIT 1
                    """,
                    address=addr, city=city, state=st
                ).single()
                if rec and rec["id"]:
                    resolved.append(str(rec["id"]))
    return resolved

def _format_context(rows):
    if not rows:
        return "No matching properties."
    return "\n".join(
        f"{r['address']} — {r.get('beds','?')}bd/{r.get('baths','?')}ba, ${r.get('price','?')}, ~{r.get('meters','?')}m"
        for r in rows
    )

@router.post("/rag/hybrid")
async def rag_hybrid(body: HybridQuery):
    """
    Гибридный RAG: LangChain(Qdrant) → Neo4j фильтры (state/price/beds/geo) → LLM.
    Тело:
    {
      "query": "apartment near Leander",
      "k": 200,
      "state": "TX",
      "max_price": 3000,
      "min_beds": 1,
      "lat": 30.5780,
      "lon": -97.8531,
      "radius_m": 50000
    }
    """
    if not ENABLED:
        raise HTTPException(
            status_code=503,
            detail=f"Hybrid endpoint disabled: {str(_ERR)}. Install LangChain + Qdrant + langchain-openai."
        )

    # 1) LangChain → Qdrant семантический поиск
    retriever = vs.as_retriever(search_kwargs={"k": body.k})
    docs = retriever.get_relevant_documents(body.query)

    # 2) вытащить Property.id из metadata (или fallback по адресу)
    ids = _resolve_ids_from_docs(docs)

    # 3) Neo4j фильтрация
    filtered = _neo4j_filter(
        ids=ids,
        state=body.state,
        max_price=body.max_price,
        min_beds=body.min_beds,
        origin=(body.lat, body.lon),
        radius_m=body.radius_m
    )

    # 4) Сформировать контекст и сгенерить ответ
    context = _format_context(filtered)
    msgs = prompt.format_messages(question=body.query, context=context)
    resp = llm.invoke(msgs)

    return {
        "query": body.query,
        "results": filtered,
        "answer": resp.content,
        "ctx_count": len(docs),
        "matched_ids": ids
    }
