# 🤖 Agentic AI Assistant System

> A modular, scalable AI assistant that goes beyond basic RAG — combining multi-step reasoning, dynamic tool usage, persistent memory, and document retrieval into a production-ready backend.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🧠 **Agentic Reasoning** | Uses LangGraph to decide when to answer directly, search the web, or retrieve from documents |
| 📄 **Local RAG** | Upload PDFs or text files — chunked, embedded, and stored locally with zero API costs |
| 💬 **Conversational Memory** | Thread-level checkpointers maintain context across interactions |
| 🔧 **Custom Tools** | Built-in math engine and real-time web search via Tavily |
| ⚡ **FastAPI Backend** | Fully async, production-ready API with interactive Swagger docs |

---

## 🛠️ Tech Stack

- **Core Frameworks** — [FastAPI](https://fastapi.tiangolo.com/), [LangChain Core](https://python.langchain.com/)
- **Agent Orchestration** — [LangGraph](https://langchain-ai.github.io/langgraph/)
- **LLM** — Google Gemini via `langchain-google-genai`
- **Embeddings** — Hugging Face `sentence-transformers` (runs locally on CPU/GPU)
- **Vector Store** — FAISS (Facebook AI Similarity Search)
- **Search API** — [Tavily](https://tavily.com/)

---

## 📂 Project Structure

```
ai-assistant-system/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI application & routes
│   ├── chain.py         # LangGraph agent, logic & memory
│   ├── config.py        # Environment variables & settings
│   ├── retrieval.py     # Document parsing, FAISS & embeddings
│   └── tools.py         # Custom agent tools (Math, Search)
├── data/
│   ├── uploads/         # User-uploaded documents
│   └── vector_db/       # Local FAISS index storage
├── models/              # Downloaded HuggingFace embedding models
├── .env                 # API keys (not tracked in Git)
├── requirements.txt     # Project dependencies
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd ai-assistant-system
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the root directory:

```env
GOOGLE_API_KEY=your_gemini_api_key
TAVILY_API_KEY=tvly-your_tavily_api_key
```

---

## 🏃 Running the Application

```bash
python -m app.main
```

> **Note:** On first run, the Hugging Face embedding model (`all-MiniLM-L6-v2`) will be downloaded automatically to `./models`.

Once running, open the interactive API docs at:

```
http://localhost:8000/docs
```

---

## 📡 API Reference

### `POST /upload` — Document Ingestion (RAG)

Uploads a `.pdf` or `.txt` file, chunks the text, and stores vectors in the local FAISS database.

```bash
curl -X POST 'http://localhost:8000/upload' \
  -H 'accept: application/json' \
  -H 'Content-Type: multipart/form-data' \
  -F 'file=@your_document.pdf'
```

---

### `POST /chat` — Chat with the Agent

Sends a query to the agent. It automatically routes to memory, tools, or document retrieval as needed.

**Request:**
```json
{
  "user_input": "What is the capital of France and what is 50 * 5?",
  "session_id": "user_session_01"
}
```

**Response:**
```json
{
  "session_id": "user_session_01",
  "response": "The capital of France is Paris. 50 multiplied by 5 is 250."
}
```

---

## 🔒 Environment Variables

| Variable | Description |
|---|---|
| `GOOGLE_API_KEY` | Your Google Gemini API key |
| `TAVILY_API_KEY` | Your Tavily search API key |

---

## 📄 License

This project is open source. Feel free to fork, extend, and build on it.