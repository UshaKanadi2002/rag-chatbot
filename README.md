# RAG Chatbot — LangChain + ChromaDB + FastAPI

A full **Retrieval-Augmented Generation** chatbot that lets you upload documents and chat with their contents using natural language.

---

## Architecture

```
┌──────────────┐     Upload     ┌─────────────────────────────────────┐
│   Browser    │ ────────────►  │  FastAPI Backend (main.py)          │
│  (Chat UI)   │                │                                     │
│              │ ◄──────────── │  LangChain ConversationalRAGChain   │
└──────────────┘   Answer +     │  ├─ OpenAI Embeddings              │
                   Sources      │  ├─ ChromaDB Vector Store           │
                                │  └─ GPT-3.5-turbo LLM              │
                                └─────────────────────────────────────┘
```

**Flow:**
1. Upload a PDF / TXT / Markdown file
2. LangChain splits it into 1000-token chunks with 150-token overlap
3. Each chunk is embedded via OpenAI `text-embedding-ada-002` and stored in ChromaDB
4. User asks a question → top-5 relevant chunks are retrieved
5. GPT-3.5-turbo generates an answer grounded in those chunks
6. Sources are returned alongside the answer

---

## Quick Start

### 1. Clone & Install

```bash
git clone <repo>
cd rag-chatbot
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key:
# OPENAI_API_KEY=sk-...
```

### 3. Run

```bash
cd backend
python main.py
# or: uvicorn main:app --reload --port 8000
```

Open **http://localhost:8000** in your browser.

---

## Usage

1. **Upload documents** — drag & drop or click the upload zone (PDF, TXT, or Markdown)
2. **Wait for ingestion** — the progress bar tracks embedding
3. **Ask questions** — type naturally, press Enter or click ↑
4. **See sources** — each answer shows which document chunks were used
5. **Clear & restart** — "Clear Knowledge Base" resets everything

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/api/status` | Returns loaded docs and ready status |
| `POST` | `/api/upload` | Upload a file (multipart/form-data) |
| `POST` | `/api/chat`   | Send `{"question": "..."}`, get answer + sources |
| `POST` | `/api/reset`  | Wipe vector store and chat history |

---

## Project Structure

```
rag-chatbot/
├── backend/
│   └── main.py          ← FastAPI app, LangChain RAG pipeline
├── frontend/
│   └── index.html       ← Single-file chat UI
├── requirements.txt
├── .env.example
└── README.md
```

---

## Configuration

Edit `backend/main.py` to adjust:

| Setting | Default | Description |
|---------|---------|-------------|
| `chunk_size` | 1000 | Token size per chunk |
| `chunk_overlap` | 150 | Overlap between chunks |
| `k` (retriever) | 5 | Number of chunks retrieved per query |
| `model` | `gpt-3.5-turbo` | LLM model (swap for `gpt-4` etc.) |
| `temperature` | 0.2 | LLM temperature |

---

## Extending

- **Swap vector store**: Replace `Chroma` with `FAISS`, `Pinecone`, `Weaviate`, etc.
- **Swap LLM**: Replace `ChatOpenAI` with `ChatAnthropic`, `Ollama`, etc.
- **Add auth**: Use FastAPI's `Depends` + JWT tokens
- **Per-user sessions**: Replace the global `vector_store` dict with a `user_id → store` map
- **Streaming**: Switch to `AsyncIterator` responses with `StreamingResponse`
