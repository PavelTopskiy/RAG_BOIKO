# src/backend/app/graphs/langgraph_rag.py
from __future__ import annotations
from typing import TypedDict, List, Dict, Any, Tuple, Optional
import re, json, requests
from uuid import uuid4

# --- LangGraph
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# --- OpenAI (в проекте уже есть клиент; если нет — раскомментируй нижние 2 строки)
from openai import OpenAI
client = OpenAI()

# --- Твои утилиты: подхватываем эмбеддер, константы, драйвер Neo4j
# если у тебя имена модулей другие — поправь импорт
from app.utils import (
    get_embedding,         # -> list[float]
    QDRANT_URL,            # -> str
    COLLECTION_NAME,       # -> str
    neo_driver,            # -> neo4j.Driver
)

# ==========================
# ПАРСЕР ЗАПРОСА (без LLM)
# ==========================

CITY_LOOKUP = {
    # city -> (STATE_ABBR, lat, lon). Добавь/расширь под свои данные
    "los angeles": ("CA", 34.0522, -118.2437),
    "chicago": ("IL", 41.8781, -87.6298),
    "austin": ("TX", 30.2672, -97.7431),
    "new york": ("NY", 40.7128, -74.0060),
    "seattle": ("WA", 47.6062, -122.3321),
    "boston": ("MA", 42.3601, -71.0589),
    "miami": ("FL", 25.7617, -80.1918),
    "houston": ("TX", 29.7604, -95.3698),
    "dallas": ("TX", 32.7767, -96.7970),
    "denver": ("CO", 39.7392, -104.9903),
    "san francisco": ("CA", 37.7749, -122.4194),
    "phoenix": ("AZ", 33.4484, -112.0740),
    "portland": ("OR", 45.5152, -122.6784),
    "atlanta": ("GA", 33.7490, -84.3880),
    "washington": ("DC", 38.9072, -77.0369),
}

STATE_ABBR = {
    "alabama":"AL","alaska":"AK","arizona":"AZ","arkansas":"AR","california":"CA","colorado":"CO","connecticut":"CT",
    "delaware":"DE","florida":"FL","georgia":"GA","hawaii":"HI","idaho":"ID","illinois":"IL","indiana":"IN",
    "iowa":"IA","kansas":"KS","kentucky":"KY","louisiana":"LA","maine":"ME","maryland":"MD","massachusetts":"MA",
    "michigan":"MI","minnesota":"MN","mississippi":"MS","missouri":"MO","montana":"MT","nebraska":"NE","nevada":"NV",
    "new hampshire":"NH","new jersey":"NJ","new mexico":"NM","new york":"NY","north carolina":"NC","north dakota":"ND",
    "ohio":"OH","oklahoma":"OK","oregon":"OR","pennsylvania":"PA","rhode island":"RI","south carolina":"SC",
    "south dakota":"SD","tennessee":"TN","texas":"TX","utah":"UT","vermont":"VT","virginia":"VA","washington":"WA",
    "west virginia":"WV","wisconsin":"WI","wyoming":"WY","district of columbia":"DC","dc":"DC"
}

NUM_WORDS = {"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,"nine":9,"ten":10}

def _to_int(x, default=None):
    try: return int(x)
    except Exception: return default

def _parse_beds(q: str) -> Optional[int]:
    # "2 bed", "2 beds", "2br", "two bedroom"
    m = re.search(r"\b(\d+)\s*(?:bed|beds|br|bd|bedroom)s?\b", q)
    if m: return _to_int(m.group(1))
    for w, n in NUM_WORDS.items():
        if re.search(rf"\b{w}\s*(?:bed|beds|br|bd|bedroom)s?\b", q): return n
    return None

def _parse_price(q: str) -> Optional[int]:
    # "under $2000", "max 2000", "budget 2k", "up to $1,800"
    m = re.search(r"(?:under|<=|less than|max|budget|up to|upto)\s*\$?\s*([0-9][0-9,\.kK]+)", q)
    if not m:
        m = re.search(r"\$?\s*([0-9][0-9,\.kK]+)\s*(?:or less|and under|max)", q)
    if not m: return None
    raw = m.group(1).lower().replace(",", "")
    if raw.endswith("k"):
        return _to_int(float(raw[:-1]) * 1000, None)
    try: return int(float(raw))
    except: return None

def _parse_radius_m(q: str) -> Optional[int]:
    # "within 10 miles", "radius 5km", "10 mi", "15km"
    m = re.search(r"(?:within|radius)\s*([0-9]+)\s*(mi|mile|miles|km|kilometer|kilometers)\b", q)
    if not m:
        m = re.search(r"\b([0-9]+)\s*(mi|mile|miles|km|kilometer|kilometers)\b", q)
    if not m: return None
    val = _to_int(m.group(1), None)
    unit = m.group(2)
    if val is None: return None
    if unit.startswith("mi"):  # miles
        return int(val * 1609.34)
    else:                       # km
        return int(val * 1000)

def _parse_city_state(q: str) -> Tuple[Optional[str], Optional[str], Optional[Tuple[float,float]]]:
    ql = q.lower()

    # 1) явное совпадение города из словаря
    for city in CITY_LOOKUP:
        if re.search(rf"\b{re.escape(city)}\b", ql):
            st, lat, lon = CITY_LOOKUP[city]
            return (city.title(), st, (lat, lon))

    # 2) “in <city>”, “near <city>”
    m = re.search(r"(?:in|near|around|close to)\s+([a-zA-Z\s]+)", ql)
    if m:
        city_guess = m.group(1).strip().rstrip(".!,?")
        # обрежем хвост типа "under 2000"
        city_guess = re.split(r"\s+(under|max|<=|less|budget|with|near|in|around)\b", city_guess)[0].strip()
        if city_guess in CITY_LOOKUP:
            st, lat, lon = CITY_LOOKUP[city_guess]
            return (city_guess.title(), st, (lat, lon))

    # 3) штат словами
    for full, abbr in STATE_ABBR.items():
        if re.search(rf"\b{re.escape(full)}\b", ql):
            return (None, abbr, None)

    # 4) штат аббревиатурой
    for abbr in set(STATE_ABBR.values()):
        if re.search(rf"\b{re.escape(abbr.lower())}\b", ql):
            return (None, abbr, None)

    return (None, None, None)

def parse_query_filters(query: str) -> dict:
    q = query.strip()
    city, state, origin = _parse_city_state(q)
    max_price = _parse_price(q) or 3000
    min_beds = _parse_beds(q) or 1
    radius_m = _parse_radius_m(q) or 15000
    return {
        "city": city,
        "state": state,
        "origin": origin,    # (lat, lon) или None
        "max_price": max_price,
        "min_beds": min_beds,
        "radius_m": radius_m,
    }

# ==========================
# ГРАФ СОСТОЯНИЯ
# ==========================

class RAGState(TypedDict, total=False):
    # input
    query: str
    city: Optional[str]
    state: Optional[str]
    max_price: int
    min_beds: int
    origin: Optional[Tuple[float, float]]
    radius_m: int
    k: int
    debug: bool

    # intermediates
    hits: List[dict]
    hit_payloads: List[dict]
    ids: List[str]
    filtered: List[dict]
    context: str

    # output
    answer: str

def qdrant_search(state: RAGState) -> RAGState:
    vec = get_embedding(state["query"])
    # фильтр по state/city, если распарсили
    must = []
    if state.get("state"):
        must.append({"key":"state", "match": {"value": state["state"]}})
    if state.get("city"):
        must.append({"key":"cityname", "match": {"value": state["city"]}})

    body = {
        "vector": vec,
        "limit": int(state.get("k", 200)),
        "with_payload": True,
        "with_vector": False,
    }
    if must:
        body["filter"] = {"must": must}

    try:
        r = requests.post(
            f"{QDRANT_URL}/collections/{COLLECTION_NAME}/points/search",
            json=body,
            timeout=30,
        )
        r.raise_for_status()
    except requests.RequestException as e:
        return {"hits": [], "hit_payloads": [], "ids": [], "filtered": [], "answer": f"Qdrant error: {e}"}

    hits = r.json().get("result", []) or []
    payloads = [(h.get("payload") or {}) for h in hits]
    ids = [str(p.get("property_id")) for p in payloads if p.get("property_id")]
    return {"hits": hits, "hit_payloads": payloads, "ids": ids}

def neo4j_filter(state: RAGState) -> RAGState:
    ids = [i for i in state.get("ids", []) if i]
    st = state.get("state")
    mx = state.get("max_price", 10**9)
    mb = state.get("min_beds", 1)
    origin = state.get("origin")
    radius_m = state.get("radius_m", 15000)

    q = """
    WITH $ids AS ids
    OPTIONAL MATCH (p:Property)
    WHERE (size(ids)=0 OR p.id IN ids)
      AND ($state IS NULL OR toUpper(p.state) = toUpper($state))
      AND (p.price IS NULL OR p.price <= $max_price)
      AND (p.beds  IS NULL OR p.beds  >= $min_beds)
    WITH p, $lat AS lat, $lon AS lon, $radius_m AS radius
    WHERE p IS NOT NULL
      AND (lat IS NULL OR lon IS NULL OR point.distance(p.location, point({latitude:lat, longitude:lon})) <= radius)
    RETURN p.id AS id, p.address AS address, p.city AS city, p.state AS state,
           p.price AS price, p.beds AS beds, p.baths AS baths,
           CASE WHEN lat IS NULL OR lon IS NULL THEN NULL
                ELSE round(point.distance(p.location, point({latitude:lat, longitude:lon}))) END AS meters
    ORDER BY coalesce(meters, 9e18) ASC, coalesce(price, 9e18) ASC
    LIMIT 20
    """
    try:
        with neo_driver.session() as s:
            data = s.run(
                q,
                ids=ids,
                state=st,
                max_price=mx,
                min_beds=mb,
                lat=origin[0] if origin else None,
                lon=origin[1] if origin else None,
                radius_m=radius_m
            ).data()
    except Exception as e:
        return {"filtered": [], "answer": f"Neo4j error: {e}"}
    return {"filtered": data}

def make_context(state: RAGState) -> RAGState:
    items = state.get("filtered", []) or []
    if not items:
        return {"context": "No matching properties."}
    lines = []
    for row in items:
        addr = row.get("address", "?")
        city = row.get("city", "?")
        st   = row.get("state", "?")
        beds = row.get("beds", "?")
        baths= row.get("baths", "?")
        price= row.get("price", "?")
        meters = row.get("meters", None)
        if isinstance(meters, dict) and "low" in meters:  # int from Neo4j
            meters = meters.get("low")
        meters_str = f" ~{meters}m" if meters is not None else ""
        lines.append(f"{addr}, {city}, {st} — {beds}bd/{baths}ba, ${price}{meters_str}")
    return {"context": "\n".join(lines)}

def generate_answer(state: RAGState) -> RAGState:
    if state.get("debug"):
        return {"answer": state.get("context", "")}
    completion = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are a helpful assistant about rental properties."},
            {"role": "user", "content":
                f"User query: {state['query']}\n\n"
                f"Matched properties:\n{state.get('context','')}\n\n"
                f"Provide a concise recommendation and top options."
            },
        ],
    )
    return {"answer": completion.choices[0].message.content}

def filtered_is_empty(state: RAGState) -> bool:
    return not state.get("filtered")

memory = MemorySaver()

def build_graph():
    g = StateGraph(RAGState)
    g.add_node("qdrant_search", qdrant_search)
    g.add_node("neo4j_filter", neo4j_filter)
    g.add_node("make_context", make_context)
    g.add_node("generate_answer", generate_answer)

    g.set_entry_point("qdrant_search")
    g.add_edge("qdrant_search", "neo4j_filter")
    g.add_edge("neo4j_filter", "make_context")
    g.add_edge("make_context", "generate_answer")
    g.add_edge("generate_answer", END)

    return g.compile(checkpointer=memory)

_graph = None

def run_langgraph_rag(
    query: str,
    *,
    k: int = 200,
    debug: bool = False,
) -> Dict[str, Any]:
    """
    Единственный внешний вход: только query.
    Всё остальное парсится автоматически.
    """
    global _graph
    if _graph is None:
        _graph = build_graph()

    # авто-парсинг
    auto = parse_query_filters(query)

    inputs: RAGState = {
        "query": query,
        "city": auto.get("city"),
        "state": auto.get("state"),
        "max_price": auto.get("max_price", 3000),
        "min_beds": auto.get("min_beds", 1),
        "origin": auto.get("origin"),         # (lat, lon) или None
        "radius_m": auto.get("radius_m", 15000),
        "k": k,
        "debug": debug,
    }

    cfg = {"configurable": {"thread_id": f"rag-{uuid4()}"}}
    out: RAGState = _graph.invoke(inputs, config=cfg)  # type: ignore

    return {
        "query": query,
        "results": out.get("filtered", []),
        "answer": out.get("answer", ""),
        "matched_ids": out.get("ids", []),
        "debug": debug,
    }
