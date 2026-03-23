"""
============================================================
Nexorant HR Policy Chatbot — Streamlit Frontend (Fixed)
============================================================
File    : Streamlit_RAGHR.py
Author  : John Daniel Bakht Singh A
Date    : March 2026

HOW TO RUN:
    streamlit run Streamlit_RAGHR.py

PRE-REQUISITES:
    - nexorant_faiss_index/ folder must exist
    - .env file with OPENAI_API_KEY
============================================================
"""

import streamlit as st
from dotenv import load_dotenv
import os

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ── Load environment ──────────────────────────────────────────────
load_dotenv()

# ── Page configuration ────────────────────────────────────────────
st.set_page_config(
    page_title="Nexorant HR Chatbot",
    page_icon="🏢",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ── Custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #f8fafc; }

    .header-banner {
        background: linear-gradient(135deg, #1a3a5c 0%, #2c5282 100%);
        padding: 2rem; border-radius: 12px;
        margin-bottom: 1.5rem; text-align: center;
    }
    .header-banner h1 { color: white; font-size: 1.8rem; font-weight: 700; margin: 0; }
    .header-banner p  { color: #bee3f8; font-size: 0.95rem; margin: 0.5rem 0 0 0; }
    .badge-online {
        display: inline-block; background: #c6f6d5; color: #276749;
        font-size: 0.75rem; font-weight: 600;
        padding: 0.2rem 0.6rem; border-radius: 20px; margin-top: 0.5rem;
    }
    .answer-card {
        background: white; border-left: 4px solid #2c5282;
        border-radius: 8px; padding: 1.2rem 1.5rem; margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    .answer-label {
        color: #2c5282; font-size: 0.8rem; font-weight: 700;
        text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.5rem;
    }
    .answer-text { color: #1a202c; font-size: 1.05rem; line-height: 1.7; }
    .source-card {
        background: #ebf8ff; border: 1px solid #bee3f8;
        border-radius: 8px; padding: 0.8rem 1.2rem; margin: 0.5rem 0;
    }
    .source-label {
        color: #2b6cb0; font-size: 0.78rem; font-weight: 700;
        text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.4rem;
    }
    .source-item { color: #2c5282; font-size: 0.9rem; padding: 0.2rem 0; }
    .source-na {
        background: #fff5f5; border: 1px solid #fed7d7;
        border-radius: 8px; padding: 0.8rem 1.2rem; margin: 0.5rem 0;
        color: #c53030; font-size: 0.9rem;
    }
    .history-item {
        background: white; border-radius: 8px; padding: 0.8rem 1rem;
        margin: 0.5rem 0; box-shadow: 0 1px 4px rgba(0,0,0,0.06);
        border-left: 3px solid #e2e8f0;
    }
    .history-question { color: #4a5568; font-size: 0.85rem; font-weight: 600; }
    .history-answer   { color: #718096; font-size: 0.85rem; margin-top: 0.3rem; }
    .sample-label {
        color: #718096; font-size: 0.82rem; font-weight: 600;
        text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.5rem;
    }
    #MainMenu {visibility: hidden;}
    footer     {visibility: hidden;}
    header     {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ── Load FAISS + RAG chain — cached once per session ──────────────
@st.cache_resource
def load_rag_pipeline():
    embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
    vectorstore = FAISS.load_local(
        "nexorant_faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )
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
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt | llm | StrOutputParser()
    )
    return rag_chain, retriever, vectorstore.index.ntotal


def get_sources(retriever, question, answer):
    retrieved_docs = retriever.invoke(question)
    sources = []
    for doc in retrieved_docs:
        source = doc.metadata.get("source", "Unknown")
        page   = doc.metadata.get("page", 0) + 1
        entry  = f"📄 {source} — Page {page}"
        if entry not in sources:
            sources.append(entry)
    if "I don't have that information" in answer:
        return None
    return sources


# ══════════════════════════════════════════════════════════════════
# SESSION STATE — initialise before any widget
# ══════════════════════════════════════════════════════════════════
if "chat_history"     not in st.session_state:
    st.session_state.chat_history = []
if "current_question" not in st.session_state:
    st.session_state.current_question = ""
if "trigger_answer"   not in st.session_state:
    st.session_state.trigger_answer = False


# ══════════════════════════════════════════════════════════════════
# UI
# ══════════════════════════════════════════════════════════════════

# Header
st.markdown("""
<div class="header-banner">
    <h1>🏢 Nexorant HR Policy Chatbot</h1>
    <p>Ask any question about Nexorant's HR policies — instant, accurate answers</p>
    <span class="badge-online">● Live</span>
</div>
""", unsafe_allow_html=True)

# Load pipeline
with st.spinner("Loading HR knowledge base..."):
    try:
        rag_chain, retriever, total_vectors = load_rag_pipeline()
        st.success(f"HR Policy Handbook loaded — {total_vectors} policy sections indexed")
    except Exception as e:
        st.error(f"Failed to load: {str(e)}")
        st.stop()

# Sample question buttons
st.markdown('<p class="sample-label">Try asking</p>', unsafe_allow_html=True)

sample_questions = [
    "How many casual leaves do I get per year?",
    "What is the maternity leave policy?",
    "How much learning budget do I have?",
    "What is the notice period for resignation?",
    "How does the 401k matching work?",
]

cols = st.columns(3)
for i, q in enumerate(sample_questions[:3]):
    with cols[i]:
        if st.button(q, key=f"s_{i}", use_container_width=True):
            st.session_state.current_question = q
            st.session_state.trigger_answer   = True

cols2 = st.columns(2)
for i, q in enumerate(sample_questions[3:]):
    with cols2[i]:
        if st.button(q, key=f"s2_{i}", use_container_width=True):
            st.session_state.current_question = q
            st.session_state.trigger_answer   = True

st.markdown("---")

# Text input
st.markdown("#### Ask a question")

question = st.text_input(
    label="question",
    value=st.session_state.current_question,
    placeholder="e.g. How many sick leaves do I get per year?",
    label_visibility="collapsed"
)
# Keep session state in sync with manual typing
if question != st.session_state.current_question:
    st.session_state.current_question = question
    st.session_state.trigger_answer   = False

col_ask, col_clear = st.columns([3, 1])
with col_ask:
    ask_clicked = st.button("🔍 Get Answer", type="primary", use_container_width=True)
with col_clear:
    clear_clicked = st.button("🗑 Clear", use_container_width=True)

if clear_clicked:
    st.session_state.chat_history     = []
    st.session_state.current_question = ""
    st.session_state.trigger_answer   = False
    st.rerun()

# Fire RAG when button clicked OR sample button triggered
should_answer = ask_clicked or st.session_state.trigger_answer

if should_answer:
    st.session_state.trigger_answer = False   # reset flag
    q = st.session_state.current_question.strip()
    if q:
        with st.spinner("Searching HR policy..."):
            answer  = rag_chain.invoke(q)
            sources = get_sources(retriever, q, answer)
            st.session_state.chat_history.insert(0, {
                "question": q,
                "answer":   answer,
                "sources":  sources
            })
    else:
        st.warning("Please enter a question first.")

# Latest answer
if st.session_state.chat_history:
    latest = st.session_state.chat_history[0]
    st.markdown("#### Answer")
    st.markdown(f"""
    <div class="answer-card">
        <div class="answer-label">Answer</div>
        <div class="answer-text">{latest['answer']}</div>
    </div>""", unsafe_allow_html=True)

    if latest['sources']:
        sources_html = "".join(
            f'<div class="source-item">{s}</div>' for s in latest['sources']
        )
        st.markdown(f"""
        <div class="source-card">
            <div class="source-label">Source(s)</div>
            {sources_html}
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="source-na">
            ⚠️ Source: Not applicable — topic not covered in policy documents
        </div>""", unsafe_allow_html=True)

# Chat history
if len(st.session_state.chat_history) > 1:
    st.markdown("---")
    st.markdown("#### Previous questions this session")
    for item in st.session_state.chat_history[1:]:
        st.markdown(f"""
        <div class="history-item">
            <div class="history-question">Q: {item['question']}</div>
            <div class="history-answer">A: {item['answer'][:120]}{'...' if len(item['answer']) > 120 else ''}</div>
        </div>""", unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#a0aec0; font-size:0.8rem;'>"
    "Nexorant HR Policy Chatbot · Powered by RAG + OpenAI · "
    "Built by John Daniel · Answers grounded in HR Policy Handbook only"
    "</p>", unsafe_allow_html=True
)