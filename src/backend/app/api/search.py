from fastapi import APIRouter, Query, HTTPException, Request
from app.utils import query_qdrant, query_qdrant_graph
from pydantic import BaseModel

router = APIRouter()

@router.get("/search/qdrant")
def search_qdrant(
    q: str = Query(..., description="Пользовательский запрос"),
    k: int = Query(3, ge=1, le=50)
):
    """
    Простой RAG: только Qdrant → LLM.
    """
    answer = query_qdrant(q, k=k, text_key="text")
    return {"answer": answer}

@router.get("/search/graph")
def search_graph(
    q: str = Query(..., description="Пользовательский запрос"),
    state: str = Query("CA"),
    max_price: int = Query(2000, ge=0),
    min_beds: int = Query(2, ge=0),
    lat: float = Query(34.05, description="origin latitude"),
    lon: float = Query(-118.25, description="origin longitude"),
    radius_m: int = Query(15000, ge=0),
    k: int = Query(200, ge=1, le=500)
):
    """
    Комбинированный RAG: Qdrant (semantic) → Neo4j (filters/geo) → LLM.
    """
    result = query_qdrant_graph(
        query=q,
        k=k,
        state=state,
        max_price=max_price,
        min_beds=min_beds,
        origin=(lat, lon),
        radius_m=radius_m,
    )
    return result


@router.post("/search/text")
async def search_text_only(request: Request):
    raw = (await request.body()).decode("utf-8").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="Request body must contain plain text.")
    # простой RAG только через Qdrant (можно заменить на query_qdrant_graph, если захочешь граф)
    answer = query_qdrant(raw, k=5, text_key="text")
    return {"answer": answer}

class TextQuery(BaseModel):
    query: str

@router.post("/search/text")
async def search_text_only(body: TextQuery):
    from app.utils import query_qdrant
    text = body.query.strip()
    if not text:
        raise HTTPException(status_code=400, detail="query must be a non-empty string")
    answer = query_qdrant(text, k=5, text_key="text")
    return {"question": text, "answer": answer}
