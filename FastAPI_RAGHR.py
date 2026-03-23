"""
============================================================
Nexorant HR Policy Chatbot — FastAPI Backend
============================================================
File    : FastAPI_RAGHR.py
Author  : John Daniel Bakht Singh A
Date    : March 2026

HOW TO RUN:
    uvicorn FastAPI_RAGHR:app --reload

ENDPOINTS:
    GET  /        → health check
    POST /ask     → ask HR policy question

PRE-REQUISITES:
    - nexorant_faiss_index/ folder must exist
      (run hrc_rag.ipynb Cells 1-4 first time)
    - .env file with OPENAI_API_KEY
    - pip install fastapi uvicorn langchain-community
      langchain-openai langchain-core langchain-text-splitters
      faiss-cpu python-dotenv
============================================================
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
import os

# LangChain imports
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ── Load environment variables ────────────────────────────────────
load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY not found. Check your .env file.")

# ── Initialise FastAPI app ────────────────────────────────────────
app = FastAPI(
    title="Nexorant HR Policy Chatbot",
    description="RAG-powered HR policy Q&A — Built by John Daniel",
    version="1.0.0"
)

# ── Load FAISS index ONCE at startup ──────────────────────────────
# Loading here means: one disk read when server starts
# All 500 employees share the same in-memory index
# Never reload per request — that would crash the server
print("Loading FAISS index from disk...")

embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")

vectorstore = FAISS.load_local(
    "nexorant_faiss_index",
    embeddings,
    allow_dangerous_deserialization=True  # We trust our own generated index
)

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

print(f"FAISS index loaded successfully")
print(f"Total vectors in index: {vectorstore.index.ntotal}")

# ── Prompt Template ───────────────────────────────────────────────
prompt_template = """You are an HR assistant for Nexorant Technologies Inc.
Use ONLY the context provided below to answer the employee's question.
If the answer is not in the context, say "I don't have that information in the HR policy documents."
Do not make up any information.

Context:
{context}

Question:
{question}

Answer:"""

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

# ── LLM ───────────────────────────────────────────────────────────
# temperature=0 — deterministic answers
# Same policy question always returns same answer
# No creativity in HR policy responses
llm = ChatOpenAI(
    model_name="gpt-3.5-turbo",
    temperature=0
)

# ── Format retrieved chunks into plain text ───────────────────────
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# ── Build LCEL RAG chain ──────────────────────────────────────────
# Flow: question → retrieve chunks → format → prompt → LLM → string
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

print("RAG chain built successfully")
print("API is ready to serve requests")


# ══════════════════════════════════════════════════════════════════
# REQUEST & RESPONSE SCHEMAS
# ══════════════════════════════════════════════════════════════════

class QuestionRequest(BaseModel):
    question: str

    class Config:
        json_schema_extra = {
            "example": {
                "question": "How many casual leaves do I get per year?"
            }
        }


class AnswerResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]

    class Config:
        json_schema_extra = {
            "example": {
                "question": "How many casual leaves do I get per year?",
                "answer": "Employees are entitled to 6 casual leave days per calendar year.",
                "sources": ["Nexorant_HR_Policy_Handbook.pdf — Page 4"]
            }
        }


# ══════════════════════════════════════════════════════════════════
# ENDPOINTS
# ══════════════════════════════════════════════════════════════════

@app.get("/")
def health_check():
    """
    Health check endpoint.
    Confirms API is running and FAISS index is loaded.
    """
    return {
        "status": "running",
        "app": "Nexorant HR Policy Chatbot",
        "version": "1.0.0",
        "vectors_loaded": vectorstore.index.ntotal,
        "model": "gpt-3.5-turbo",
        "embeddings": "text-embedding-ada-002"
    }


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    """
    Ask any HR policy question.
    Returns answer grounded in the Nexorant HR Policy Handbook.
    Includes source page citations.
    """

    # Validate question is not empty
    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    # Step 1 — Generate answer via RAG chain
    answer = rag_chain.invoke(request.question)

    # Step 2 — Get source citations from retrieved chunks
    retrieved_docs = retriever.invoke(request.question)
    sources = []
    for doc in retrieved_docs:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", 0) + 1  # page is 0-indexed
        entry = f"{source} — Page {page}"
        if entry not in sources:
            sources.append(entry)

    # Step 3 — Smart source handling
    # Don't show misleading sources when answer not found
    if "I don't have that information" in answer:
        sources = ["Not applicable — topic not covered in policy documents"]

    return AnswerResponse(
        question=request.question,
        answer=answer,
        sources=sources
    )