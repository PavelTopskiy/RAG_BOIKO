# src/backend/app/api/rag_langchain.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import os

router = APIRouter()

# ----- body-модель, чтобы Swagger показал поле ввода -----
class TextQuery(BaseModel):
    query: str

# ----- «мягкие» импорты: если LC нет, эндпоинт вернёт 503, но сервис не упадёт -----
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
    vs = LCQdrant(
        client=_qdr_client,
        collection_name=QDRANT_COLLECTION,
        embeddings=emb,
        content_payload_key="text",
    )
    retriever = vs.as_retriever(search_kwargs={"k": 5})
    llm = ChatOpenAI(model="gpt-4o", temperature=0, api_key=OPENAI_API_KEY)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant for rental property search. Use the context to answer briefly and concretely."),
        ("human", "Question: {question}\n\nContext:\n{context}")
    ])

    def _fmt(docs):
        return "\n\n".join(getattr(d, "page_content", str(d)) for d in docs) if docs else "No relevant context."

@router.post("/rag/langchain")
async def rag_langchain_text(body: TextQuery):
    """
    RAG через LangChain. Тело запроса:
    {
      "query": "2 bedroom apartment near Leander under $1500"
    }
    """
    if not ENABLED:
        raise HTTPException(
            status_code=503,
            detail=f"LangChain endpoint is disabled: {_ERR!s}. Install compatible packages to enable."
        )

    question = body.query.strip()
    if not question:
        raise HTTPException(status_code=400, detail="query must be a non-empty string")

    docs = retriever.get_relevant_documents(question)
    ctx = _fmt(docs)
    msgs = prompt.format_messages(question=question, context=ctx)
    resp = llm.invoke(msgs)
    return {"question": question, "answer": resp.content, "ctx_count": len(docs)}
