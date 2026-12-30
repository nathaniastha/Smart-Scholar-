"""
Smart Scholar AI - FastAPI Python REST Server
Main application entry point providing RAG search, document parsing,
vector embedding projection, flashcard generation, quiz APIs, and User Authentication.
"""

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import uvicorn
import re
import sys
import time

from rag_engine import chunk_document, build_vector_store, retrieve_context_for_query, tokenize_text
from document_parser import parse_pdf_bytes, parse_text_content
from llm_service import synthesize_rag_response, generate_flashcards_python, generate_quiz_python

app = FastAPI(
    title="Smart Scholar AI - Python RAG API & User Portal",
    description="Python FastAPI REST Server powering Retrieval-Augmented Generation & User Authentication for Academic Learning",
    version="1.1.0"
)

# Enable CORS for React frontend (http://localhost:5173 or relative)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory User DB with Demo Accounts
USERS_DB = [
    {
        "id": "usr-1",
        "name": "Alex Chen",
        "email": "student@smartscholar.ai",
        "password": "demo123",
        "major": "Computer Science & AI",
        "role": "Senior Undergraduate",
        "avatar": "https://api.dicebear.com/7.x/avataaars/svg?seed=Alex",
        "joinedDate": "2026-07-20"
    },
    {
        "id": "usr-2",
        "name": "Dr. Maya Lin",
        "email": "researcher@smartscholar.ai",
        "password": "demo123",
        "major": "Quantum Information Science",
        "role": "Postdoc Fellow",
        "avatar": "https://api.dicebear.com/7.x/avataaars/svg?seed=Maya",
        "joinedDate": "2026-07-22"
    }
]

# In-memory document storage
SAMPLE_DOCUMENTS = [
    {
        "id": "doc-rag-architecture-2024",
        "title": "Retrieval-Augmented Generation (RAG) for Academic Knowledge Discovery",
        "authors": "Dr. Elena Vance, Prof. Marcus Sterling",
        "journal": "Journal of Artificial Intelligence Research & Education (2024)",
        "category": "Computer Science & AI",
        "uploadDate": "2026-07-20",
        "tags": ["RAG", "Vector Search", "Transformers", "LLM", "Embeddings"],
        "summary": "A comprehensive investigation into hybrid vector search and semantic reranking for scholarly paper retrieval. Demonstrates a 34% reduction in hallucination rates when combining TF-IDF lexical matching with dense cosine vector embeddings.",
        "content": """Abstract: Large Language Models (LLMs) often exhibit factual hallucinations when queried on highly specialized academic domains. Retrieval-Augmented Generation (RAG) mitigates this limitation by referencing an authoritative external knowledge base prior to generating a textual response. This paper presents an optimized RAG framework tailored for scholarly literature.

Section 1: Ingestion & Text Chunking
Document chunking forms the foundation of any RAG system. We evaluate three distinct chunking strategies: (a) Fixed-size sliding windows (256 tokens with 50-token overlap), (b) Semantic sentence boundary splitting using natural language tokenizers, and (c) Hierarchical document structural chunking based on Markdown/LaTeX headings. Our empirical results indicate that hierarchical chunking preserves context boundaries most effectively, yielding an 18% improvement in downstream retrieval recall.

Section 2: Vector Embedding Projection & Dense Retrieval
Once text chunks are extracted, they are mapped into a high-dimensional vector embedding space. Modern transformer models such as text-embedding-3-small transform arbitrary textual strings into 1536-dimensional dense floating-point vectors. Distance metrics like Cosine Similarity, Euclidean Distance, and Dot Product determine the semantic proximity between user queries and document chunks. Cosine similarity score is defined as:
Cosine Similarity = (A · B) / (||A|| * ||B||)
Where A represents the query vector and B represents the document chunk embedding vector.

Section 3: Hybrid Retrieval & RAG Context Reranking
While dense vector search captures conceptual semantics, it occasionally misses exact acronyms, equations, or named entities. To resolve this, Smart Scholar AI implements a Hybrid Retrieval Pipeline combining BM25/TF-IDF lexical search with Dense Vector Cosine Similarity. Top-K candidates retrieved from both methods are merged using Reciprocal Rank Fusion (RRF), passed through a Cross-Encoder Reranker, and injected into the LLM system prompt.

Section 4: Citation Back-referencing & Grounding
To guarantee academic integrity, the generated response must link every factual assertion to its original document chunk metadata. Each citation tag specifies the document ID, section header, chunk index, and cosine relevance confidence percentage score."""
    },
    {
        "id": "doc-quantum-computing-2025",
        "title": "Quantum Supremacy & Fault-Tolerant Qubit Systems",
        "authors": "Dr. Aris Thorne, Quantum Systems Group",
        "journal": "Nature Physics & Quantum Information (2025)",
        "category": "Quantum Physics",
        "uploadDate": "2026-07-22",
        "tags": ["Quantum", "Superconducting Qubits", "Quantum Decoherence", "Error Correction"],
        "summary": "Explores fault-tolerant quantum error correction codes using surface codes and topological qubits. Achieves 99.9% gate fidelity on a 128-qubit processor.",
        "content": """Abstract: Quantum computing holds transformative potential for cryptography, molecular modeling, and complex optimization problems. However, quantum decoherence and environmental noise introduce significant gate errors during execution.

Section 1: Qubit Superposition & Entanglement
Unlike classical binary bits that exist in state |0⟩ or |1⟩, a quantum bit (qubit) can exist in a superposition state:
|Ψ⟩ = α|0⟩ + β|1⟩
where |α|² + |β|² = 1. Quantum entanglement allows two or more qubits to share a unified quantum state regardless of distance, enabling instantaneous state correlations essential for quantum key distribution (QKD).

Section 2: Quantum Error Correction Codes
Surface codes represent the leading candidate for fault-tolerant quantum error correction. By arranging physical qubits on a 2D square lattice with alternating data and syndrome measurement qubits, phase-flip and bit-flip errors can be identified and corrected without collapsing the underlying quantum information state.

Section 3: Cryogenic Control & Microwave Pulse Shaping
Superconducting transmons operate at sub-Kelvin temperatures (15 millikelvin) inside dilution refrigerators. Precision microwave pulses at 4-8 GHz drive single-qubit Rabi oscillations and two-qubit iSWAP/CZ gates. Thermal noise suppression is paramount for scaling to million-qubit fault-tolerant systems."""
    }
]

DOCUMENTS_DB = list(SAMPLE_DOCUMENTS)

# Pydantic Schemas
class AuthLoginSchema(BaseModel):
    email: str
    password: str

class AuthSignupSchema(BaseModel):
    name: str
    email: str
    password: str
    major: Optional[str] = "Computer Science & AI"
    role: Optional[str] = "Student"

class ChunkOptionsSchema(BaseModel):
    chunkSize: Optional[int] = 320
    chunkOverlap: Optional[int] = 60
    strategy: Optional[str] = "sentence"

class QueryRequestSchema(BaseModel):
    query: str
    chunkOptions: Optional[ChunkOptionsSchema] = None
    promptMode: Optional[str] = "academic"
    topK: Optional[int] = 4

@app.get("/")
def read_root():
    return {
        "status": "online",
        "message": "Smart Scholar AI - Python FastAPI RAG & Auth Server",
        "python_version": sys.version,
        "docs_url": "/docs"
    }

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "engine": "Python NumPy + Scikit-Learn TF-IDF RAG",
        "total_documents": len(DOCUMENTS_DB),
        "registered_users": len(USERS_DB)
    }

# ==================== AUTHENTICATION API ENDPOINTS ====================

@app.post("/api/auth/signup")
def signup_user(payload: AuthSignupSchema):
    # Check if user already exists
    existing = next((u for u in USERS_DB if u["email"].lower() == payload.email.lower()), None)
    if existing:
        raise HTTPException(status_code=400, detail="An account with this email already exists.")

    new_user = {
        "id": f"usr-{int(time.time())}",
        "name": payload.name,
        "email": payload.email,
        "password": payload.password,
        "major": payload.major or "Computer Science & AI",
        "role": payload.role or "Student",
        "avatar": f"https://api.dicebear.com/7.x/avataaars/svg?seed={payload.name.replace(' ', '')}",
        "joinedDate": time.strftime("%Y-%m-%d")
    }

    USERS_DB.append(new_user)
    
    # Return user profile without raw password
    user_response = {k: v for k, v in new_user.items() if k != "password"}
    return {
        "message": "Account created successfully",
        "user": user_response,
        "token": f"token-{new_user['id']}-{int(time.time())}"
    }

@app.post("/api/auth/login")
def login_user(payload: AuthLoginSchema):
    user = next((u for u in USERS_DB if u["email"].lower() == payload.email.lower()), None)
    if not user or user["password"] != payload.password:
        raise HTTPException(status_code=401, detail="Invalid email address or password.")

    user_response = {k: v for k, v in user.items() if k != "password"}
    return {
        "message": "Login successful",
        "user": user_response,
        "token": f"token-{user['id']}-{int(time.time())}"
    }

@app.post("/api/auth/logout")
def logout_user():
    return {"message": "Logged out successfully"}

# ==================== RAG & DOCUMENT API ENDPOINTS ====================

@app.get("/api/documents")
def get_documents():
    return {"documents": DOCUMENTS_DB}

@app.post("/api/upload")
async def upload_document(
    file: Optional[UploadFile] = File(None),
    title: Optional[str] = Form(None),
    category: Optional[str] = Form(None),
    text_content: Optional[str] = Form(None)
):
    if file:
        file_bytes = await file.read()
        if file.filename.endswith('.pdf'):
            doc = parse_pdf_bytes(file_bytes, file.filename)
        else:
            doc = parse_text_content(file_bytes.decode('utf-8', errors='ignore'), file.filename)
    elif text_content:
        doc = parse_text_content(text_content, title or "Pasted Notes")
        if category:
            doc['category'] = category
    else:
        raise HTTPException(status_code=400, detail="Must provide either a file upload or text content.")

    DOCUMENTS_DB.insert(0, doc)
    return {"message": "Document uploaded successfully", "document": doc}

@app.post("/api/chunk")
def process_chunking(options: ChunkOptionsSchema):
    all_chunks = []
    for doc in DOCUMENTS_DB:
        chunks = chunk_document(doc, options.dict())
        all_chunks.extend(chunks)
    return {"chunksCount": len(all_chunks), "chunks": all_chunks}

@app.post("/api/vector-store")
def process_vector_store(options: ChunkOptionsSchema):
    all_chunks = []
    for doc in DOCUMENTS_DB:
        chunks = chunk_document(doc, options.dict())
        all_chunks.extend(chunks)
    
    vector_data = build_vector_store(all_chunks)
    return {
        "totalChunks": len(all_chunks),
        "vocabularySize": len(vector_data.get('vocabulary', [])),
        "vectorStore": vector_data.get('vectorStore', [])
    }

@app.post("/api/query")
def execute_rag_query(payload: QueryRequestSchema):
    opts = payload.chunkOptions.dict() if payload.chunkOptions else {}
    all_chunks = []
    for doc in DOCUMENTS_DB:
        chunks = chunk_document(doc, opts)
        all_chunks.extend(chunks)
        
    vector_data = build_vector_store(all_chunks)
    retrieval_res = retrieve_context_for_query(payload.query, vector_data, top_k=payload.topK or 4)
    matches = retrieval_res['matches']
    
    synthesis = synthesize_rag_response(payload.query, matches, prompt_mode=payload.promptMode or 'academic')
    
    return {
        "query": payload.query,
        "executionTimeMs": retrieval_res['executionTimeMs'],
        "totalEvaluatedChunks": retrieval_res['totalEvaluatedChunks'],
        "retrievedChunks": matches,
        "response": synthesis['text'],
        "citations": synthesis['citations']
    }

@app.post("/api/flashcards")
def get_flashcards(options: Optional[ChunkOptionsSchema] = None):
    opts = options.dict() if options else {}
    all_chunks = []
    for doc in DOCUMENTS_DB:
        all_chunks.extend(chunk_document(doc, opts))
    cards = generate_flashcards_python(all_chunks)
    return {"flashcards": cards}

@app.post("/api/quiz")
def get_quiz(options: Optional[ChunkOptionsSchema] = None):
    opts = options.dict() if options else {}
    all_chunks = []
    for doc in DOCUMENTS_DB:
        all_chunks.extend(chunk_document(doc, opts))
    quiz = generate_quiz_python(all_chunks)
    return {"quiz": quiz}

if __name__ == "__main__":
    print("Starting Python FastAPI RAG & Auth Server on http://localhost:8000 ...")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
