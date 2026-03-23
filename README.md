# RAG Document Q&A Chatbot

> Ask questions about any document in plain English. Get instant, grounded answers with source citations. Built with LangChain, FAISS, OpenAI, FastAPI, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![LangChain](https://img.shields.io/badge/LangChain-1.x-green)
![FastAPI](https://img.shields.io/badge/FastAPI-latest-teal)
![Streamlit](https://img.shields.io/badge/Streamlit-latest-red)
![OpenAI](https://img.shields.io/badge/OpenAI-Ada--002-orange)

---

## What This Does

This project demonstrates a production-ready **RAG (Retrieval Augmented Generation)** pipeline that:

- Loads any PDF document and indexes it for semantic search
- Answers natural language questions grounded in the document
- Cites the exact page number for every answer
- Refuses to hallucinate — admits when information isn't in the document
- Exposes both a REST API (FastAPI) and a browser UI (Streamlit)

**Demo uses:** Nexorant Technologies HR Policy Handbook  
**Same architecture deploys to:** Legal contracts, product manuals, compliance docs, customer support knowledge bases

---

## Architecture
```
PDF Document
     ↓
PyPDFLoader → RecursiveCharacterTextSplitter (500 chars, 50 overlap)
     ↓
OpenAI Ada-002 Embeddings → FAISS Vector Store (saved to disk)
     ↓
User Question → Embed → FAISS Search → Top 3 Chunks Retrieved
     ↓
LangChain LCEL Chain → PromptTemplate → GPT-3.5-turbo (temperature=0)
     ↓
Answer + Source Citations → FastAPI JSON or Streamlit UI
```

---

## Tech Stack

| Component | Technology |
|---|---|
| PDF Loading | PyPDFLoader (LangChain Community) |
| Text Chunking | RecursiveCharacterTextSplitter |
| Embeddings | OpenAI Ada-002 (text-embedding-ada-002) |
| Vector Store | FAISS (Facebook AI Similarity Search) |
| RAG Chain | LangChain LCEL |
| LLM | GPT-3.5-turbo (temperature=0) |
| Backend API | FastAPI + Pydantic |
| Frontend UI | Streamlit |

---

## Project Structure
```
RAG-Document-QA-Chatbot/
├── hrc_rag.ipynb                     # Development notebook (Cells 1-8)
├── FastAPI_RAGHR.py                  # REST API backend
├── Streamlit_RAGHR.py                # Browser UI frontend
├── Nexorant_HR_Policy_Handbook.pdf   # Demo document
├── nexorant_faiss_index/
│   ├── index.faiss                   # Vector store (62,976 numbers)
│   └── index.pkl                     # Chunk text + metadata
├── requirements.txt
└── .gitignore
```

---

## Quick Start

### Prerequisites
- Python 3.12+
- OpenAI API key

### Setup
```bash
# Clone the repo
git clone https://github.com/JohnDBSDSN/RAG-Document-QA-Chatbot.git
cd RAG-Document-QA-Chatbot

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Create .env file
echo OPENAI_API_KEY=your-key-here > .env
```

### Run the Streamlit UI
```bash
streamlit run Streamlit_RAGHR.py
# Opens at http://localhost:8501
```

### Run the FastAPI Backend
```bash
uvicorn FastAPI_RAGHR:app --reload
# API at http://localhost:8000
# Docs at http://localhost:8000/docs
```

---

## API Usage

### Health Check
```bash
GET http://localhost:8000/
```

### Ask a Question
```bash
POST http://localhost:8000/ask
Content-Type: application/json

{
  "question": "How many casual leaves do employees get per year?"
}
```

### Response
```json
{
  "question": "How many casual leaves do employees get per year?",
  "answer": "Employees are entitled to 6 casual leave days per calendar year.",
  "sources": [
    "Nexorant_HR_Policy_Handbook.pdf — Page 4"
  ]
}
```

---

## Key Features

- **Zero hallucination** — GPT is instructed to admit when information isn't in the document
- **Source citations** — every answer includes the exact PDF page
- **Smart source handling** — no misleading page numbers when answer not found
- **Production patterns** — FAISS loaded once at startup, @st.cache_resource in Streamlit
- **Security** — API key in .env file, never in code

---

## Notebook Run Order

**First time (building the index):**
```
Cell 1 → Cell 2 → Cell 3 → Cell 4 → Cell 5 → Cell 6 → Cell 7 → Cell 8
```

**Every time after (index already exists):**
```
Cell 1 → Cell 1B → Cell 6 → Cell 7 → Cell 8
```

---

## Author

**John Daniel Bakht Singh A** — AI/ML Developer  
[LinkedIn](https://www.linkedin.com/in/john-daniel-ai/) | 
[GitHub](https://github.com/JohnDBSDSN) | 
[Medium](https://medium.com/@a.johndaniel) |
[YouTube](https://www.youtube.com/@ZenithQuest-JD/videos)

---

*Built as part of a production RAG learning project — March 2026*