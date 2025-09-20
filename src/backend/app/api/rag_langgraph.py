# src/backend/app/api/rag_langgraph.py
from fastapi import APIRouter, Query
from app.graphs.langgraph_rag import run_langgraph_rag

router = APIRouter(tags=["RAG (LangGraph)"])

@router.get("/rag/langgraph")
def rag_langgraph(
    query: str = Query(..., description="User natural language query"),
    k: int = Query(200, description="Candidates from Qdrant"),
    debug: bool = Query(False, description="If true, returns raw context instead of LLM answer"),
):
    return run_langgraph_rag(query=query, k=k, debug=debug)
