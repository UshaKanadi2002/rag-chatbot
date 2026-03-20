"""
RAG Chatbot Backend — FastAPI + LangChain + ChromaDB
"""

import os
import shutil
import uuid
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

# ── App ─────────────────────────────────────────────────────────────────────
app = FastAPI(title="RAG Chatbot API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
CHROMA_DIR = BASE_DIR / "chroma_db"
UPLOAD_DIR.mkdir(exist_ok=True)

# ── State: one vector store + chain per "session" ───────────────────────────
# For simplicity, a single global store (extend to per-user dict as needed)
vector_store: Optional[Chroma] = None
qa_chain: Optional[ConversationalRetrievalChain] = None
chat_memory = ConversationBufferMemory(
    memory_key="chat_history", return_messages=True, output_key="answer"
)
uploaded_docs: List[dict] = []


# ── Helpers ──────────────────────────────────────────────────────────────────
LOADER_MAP = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".md": UnstructuredMarkdownLoader,
}


def load_documents(file_path: str):
    ext = Path(file_path).suffix.lower()
    loader_cls = LOADER_MAP.get(ext)
    if not loader_cls:
        raise ValueError(f"Unsupported file type: {ext}")
    return loader_cls(file_path).load()


def build_chain(store: Chroma) -> ConversationalRetrievalChain:
    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0.2,
        streaming=False,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )
    retriever = store.as_retriever(search_type="similarity", search_kwargs={"k": 5})
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=chat_memory,
        return_source_documents=True,
        output_key="answer",
        verbose=False,
    )


def get_or_create_store() -> Chroma:
    embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
    if CHROMA_DIR.exists():
        return Chroma(persist_directory=str(CHROMA_DIR), embedding_function=embeddings)
    return Chroma(persist_directory=str(CHROMA_DIR), embedding_function=embeddings)


# ── Schemas ───────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str
    sources: List[dict]


class StatusResponse(BaseModel):
    status: str
    documents: List[dict]
    ready: bool


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/api/status", response_model=StatusResponse)
def status():
    return {
        "status": "ok",
        "documents": uploaded_docs,
        "ready": vector_store is not None,
    }


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    global vector_store, qa_chain

    ext = Path(file.filename).suffix.lower()
    if ext not in LOADER_MAP:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: .pdf, .txt, .md",
        )

    # Save
    unique_name = f"{uuid.uuid4().hex}_{file.filename}"
    save_path = UPLOAD_DIR / unique_name
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Load & chunk
    try:
        docs = load_documents(str(save_path))
    except Exception as e:
        save_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=f"Could not parse file: {e}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    if not chunks:
        raise HTTPException(status_code=422, detail="No text extracted from file.")

    # Embed & store
    embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
    if vector_store is None:
        vector_store = Chroma.from_documents(
            chunks, embeddings, persist_directory=str(CHROMA_DIR)
        )
    else:
        vector_store.add_documents(chunks)

    # Rebuild chain with fresh store
    qa_chain = build_chain(vector_store)

    doc_info = {
        "id": unique_name,
        "filename": file.filename,
        "chunks": len(chunks),
    }
    uploaded_docs.append(doc_info)

    return {"message": "File ingested successfully", "doc": doc_info}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if not qa_chain:
        raise HTTPException(
            status_code=400,
            detail="No documents uploaded yet. Please upload at least one document first.",
        )
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    result = qa_chain.invoke({"question": req.question})
    answer = result.get("answer", "")
    source_docs = result.get("source_documents", [])

    sources = []
    seen = set()
    for doc in source_docs:
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "")
        key = f"{src}-{page}"
        if key not in seen:
            seen.add(key)
            sources.append(
                {
                    "source": Path(src).name if src != "unknown" else src,
                    "page": page,
                    "snippet": doc.page_content[:200].strip(),
                }
            )

    return {"answer": answer, "sources": sources}


@app.post("/api/reset")
def reset():
    global vector_store, qa_chain, chat_memory, uploaded_docs
    vector_store = None
    qa_chain = None
    chat_memory.clear()
    uploaded_docs.clear()
    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
    return {"message": "Knowledge base cleared."}


# ── Serve Frontend ────────────────────────────────────────────────────────────
frontend_dir = BASE_DIR / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

    @app.get("/", response_class=FileResponse)
    def serve_index():
        return FileResponse(str(frontend_dir / "index.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
