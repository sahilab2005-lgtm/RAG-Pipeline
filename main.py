from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from qdrant_client.http.exceptions import UnexpectedResponse
from sentence_transformers import SentenceTransformer
import PyPDF2
from typing import List
import requests  #for ollama qwen3:14b

app = FastAPI(
    title=" RAG pipeline API",
    version="2.0.0"
)


# Qdrant Connection

client = QdrantClient(host="localhost", port=6333)


# Embedding Model

model = SentenceTransformer("BAAI/bge-m3")

COLLECTION = "documents"


# Create Collection 
try:
    client.get_collection(COLLECTION)
    print(f"Collection '{COLLECTION}' already exists")
except UnexpectedResponse:
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(
            size=1024,
            distance=Distance.COSINE
        )
    )
    print(f"Collection '{COLLECTION}' created")


# Request Models

class Document(BaseModel):
    id: int
    text: str

class SearchRequest(BaseModel):
    query: str
    limit: int = 3

class AskRequest(BaseModel):   # NEW
    query: str
    limit: int = 5


# Helper: Chunk text

def chunk_text(text: str, chunk_size: int = 700, overlap: int = 100) -> List[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


# Health Check

@app.get("/")
def home():
    return {
        "status": "running",
        "model": "BAAI/bge-m3",
        "collection": COLLECTION
    }


# Add Document

@app.post("/add")
def add_document(doc: Document):
    try:
        vector = model.encode(doc.text).tolist()
        client.upsert(
            collection_name=COLLECTION,
            points=[PointStruct(id=doc.id, vector=vector, payload={"text": doc.text})]
        )
        return {"status": "success", "id": doc.id, "message": "Document stored successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# =========================
# Semantic Search
# =========================
@app.post("/search")
def search_documents(request: SearchRequest):
    try:
        query_vector = model.encode(request.query).tolist()
        results = client.query_points(collection_name=COLLECTION, query=query_vector, limit=request.limit)
        response = [{"id": item.id, "score": round(item.score, 4), "text": item.payload.get("text", "")}
                    for item in results.points]
        return {"query": request.query, "matches": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# =========================
# Upload & Index PDF
# =========================
@app.post("/upload_pdf")
def upload_pdf(file: UploadFile):
    try:
        reader = PyPDF2.PdfReader(file.file)
        points, idx = [], 0

        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if not text:
                continue  # skip empty pages

            chunks = chunk_text(text)
            for chunk in chunks:
                vector = model.encode(chunk).tolist()
                points.append(
                    PointStruct(
                        id=idx,
                        vector=vector,
                        payload={"page": page_num, "chunk": chunk}
                    )
                )
                idx += 1

        client.upsert(collection_name=COLLECTION, points=points)
        return {"status": "success", "chunks_indexed": len(points)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =========================
# Semantic Search in PDF
# =========================
@app.post("/search_pdf")
def search_pdf(request: SearchRequest):
    try:
        query_vector = model.encode(request.query).tolist()
        results = client.query_points(collection_name=COLLECTION, query=query_vector, limit=request.limit)
        response = [{"id": item.id, "score": round(item.score, 4),
                     "page": item.payload.get("page"), "chunk": item.payload.get("chunk")}
                    for item in results.points]
        return {"query": request.query, "matches": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# =========================
# Ask (RAG with Qwen3 via Ollama)
# =========================
@app.post("/ask")
def ask(request: AskRequest):
    try:
        query_vector = model.encode(request.query).tolist()
        results = client.query_points(collection_name=COLLECTION, query=query_vector, limit=request.limit)
        context = "\n".join([item.payload.get("chunk", "") for item in results.points])
        prompt = f"""Answer the question based on the context below.

Question: {request.query}

Context:
{context}

Answer:"""
        response = requests.post("http://localhost:11434/api/generate",
                                 json={"model": "qwen3:14b", "prompt": prompt, "stream": False})
        if response.status_code != 200:
            raise Exception(f"Ollama error: {response.text}")
        answer = response.json().get("response", "")
        return {"query": request.query, "answer": answer, "chunks_used": len(results.points)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# =========================
# Collection Info
# =========================
@app.get("/collection")
def collection_info():
    return client.get_collection(COLLECTION)
