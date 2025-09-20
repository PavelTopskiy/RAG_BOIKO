from fastapi import APIRouter
from app.api import search
from app.api import rag_langchain
from app.api import rag_hybrid
from app.api import rag_langgraph

router = APIRouter()
router.include_router(search.router, prefix="/api", tags=["search"])
router.include_router(rag_langchain.router, prefix="/api", tags=["rag"])
router.include_router(rag_hybrid.router, prefix="/api", tags=["rag"])
router.include_router(rag_langgraph.router, prefix="/api", tags=["RAG (LangGraph)"])