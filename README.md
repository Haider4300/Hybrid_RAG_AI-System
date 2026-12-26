# 🧠 Hybrid RAG AI System

An intelligent **Hybrid Retrieval-Augmented Generation (RAG) AI System** that dynamically routes user queries between:

- 📄 Document-based Retrieval (RAG)
- 💡 General AI Responses
- 🌐 Real-Time Web Search

This project combines **semantic retrieval**, **LLMs**, **vector search**, and **live web search** into a single AI assistant capable of handling both static and dynamic knowledge sources.

> **Note on the name:** "Hybrid" here means the system mixes **three knowledge sources** (your documents, the LLM's own knowledge, and the live web) behind one router. Document retrieval itself uses dense vector search (FAISS); hybrid dense + keyword (BM25) retrieval is on the roadmap.

----

## 🚀 Live Demo

[![Live Demo](https://img.shields.io/badge/🤗%20Hugging%20Face-Live%20Demo-blue)](https://huggingface.co/spaces/Haider4300/hybrid-rag-system)

---

![Hybrid RAG Chat UI](https://raw.githubusercontent.com/Haider4300/Hybrid_RAG_AI-System/main/screenshots/screenshotschat-ui.png)

---

# 🚀 Project Highlights

✅ Hybrid AI Routing Architecture  
✅ Semantic Document Search using FAISS  
✅ Multi-Document Question Answering & Comparison  
✅ Separate Documents per Chat (a new chat starts empty)  
✅ Real-Time Web Search with Dated News Results  
✅ Follow-Up Question Rewriting for Web Search  
✅ Streaming LLM Responses  
✅ Conversation Memory (recent turns sent with each question)  
✅ FastAPI Backend + React Frontend  
✅ Groq Cloud LLM Integration (`openai/gpt-oss-20b`)  
✅ Markdown Answers (tables, lists, bold)  
✅ Persistent Multi-Chat Sessions  
✅ Source Citations with Page Numbers (documents) and Links (web)  
✅ Deployed on Hugging Face Spaces  

---

# 📌 Why This Project?

Traditional chatbots struggle to determine:

- When to retrieve information from documents
- When to answer directly using LLM knowledge
- When live/current web information is required

This project solves that problem using an intelligent routing system that dynamically selects the best response pipeline.

---

# 🏗️ System Architecture

```text
                          ┌────────────────────┐
                          │    User Query      │
                          └─────────┬──────────┘
                                    │
                                    ▼
                     ┌─────────────────────────┐
                     │ Intelligent Query Router│
                     │ (Rules + Follow-ups)   │
                     └─────────┬──────────────┘
                               │
         ┌─────────────────────┼─────────────────────┐
         │                     │                     │
         ▼                     ▼                     ▼

 ┌────────────────┐   ┌────────────────┐   ┌────────────────┐
 │  Document RAG  │   │  General LLM   │   │   Web Search   │
 └───────┬────────┘   └────────┬───────┘   └────────┬───────┘
         │                     │                     │
         ▼                     ▼                     ▼

 ┌────────────────┐   ┌────────────────┐   ┌────────────────┐
 │ FAISS VectorDB │   │ gpt-oss-20b via│   │ DuckDuckGo     │
 │ Semantic Search│   │ Groq API       │   │ (ddgs) + News  │
 └───────┬────────┘   └────────┬───────┘   └────────┬───────┘
         │                     │                     │
         ▼                     ▼                     ▼

 ┌──────────────────────────────────────────────────────────┐
 │                 Final AI Response                       │
 └──────────────────────────────────────────────────────────┘
```

---

# ⚡ How Query Routing Works

The system intelligently determines which pipeline should handle the query.

---

## 📄 Route 1 — Document RAG

Triggered when:
- User asks about uploaded documents
- User references PDFs/files
- Follow-up questions require document context

### Features
- Semantic vector search
- Multi-document retrieval and comparison ("compare both docs")
- Documents belong to the chat they were uploaded in
- Source citations
- Context-aware follow-ups ("references?", "methodology", "read carefully")
- Page-level referencing
- Reference lists (bibliographies) are kept out of normal answers and used only when you ask for references

### Example Queries

```text
"Summarize this PDF"
"What are the financial results?"
"Explain chapter 3 from the uploaded document"
"Compare both docs"
"references?"
```

---

## 💡 Route 2 — General LLM

Triggered when:
- User asks conceptual/general knowledge questions
- No uploaded document context exists

### Features
- Direct LLM response
- Fast inference
- Coding assistance
- Explanations
- AI/ML help

### Example Queries

```text
"What is deep learning?"
"Explain transformers"
"Write a Python sorting function"
```

---

## 🌐 Route 3 — Web Search

Triggered when:
- Query requires current/live information

### Features
- Real-time search (DuckDuckGo via `ddgs`, with automatic retries)
- Dated news results for "current" / "latest" questions, newest preferred
- Follow-ups like "in 2026?" or "wrong, check again" are rewritten into a full search query using the conversation
- Abbreviations expanded in searches (pm → prime minister, cm → chief minister)
- Answers cite results as [1], [2], with the source links shown under the answer
- The model is told today's date and to answer only from the results

### Example Queries

```text
"Latest GPT-5 news"
"Weather in Lahore"
"Who won yesterday's match?"
"Current PM of Pakistan?"  →  "in 2026?"
```

---

# 🧩 Core AI Engineering Concepts

This project demonstrates multiple modern AI engineering patterns used in real-world AI systems:

| Concept | Description |
|---|---|
| Retrieval-Augmented Generation (RAG) | Combines retrieval with generation |
| Semantic Search | Meaning-based retrieval |
| Vector Similarity Search | FAISS embedding search |
| Query Classification | Intelligent route selection |
| Context Injection | Injecting retrieved chunks into prompts |
| Streaming Responses | Token-by-token generation |
| Multi-Pipeline AI Systems | Combining multiple AI routes |
| Conversational Context Tracking | Persistent chat context |
| Conversation Memory | Recent turns added to every prompt |
| Query Rewriting | Follow-ups turned into standalone web searches |
| Chat-Scoped Retrieval | Each chat only searches its own documents |
| Hybrid Knowledge Systems | Static + dynamic knowledge |

---

# 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| LLM API | Groq (Free, Cloud) |
| LLM Model | openai/gpt-oss-20b (change with `GROQ_MODEL`) |
| Embeddings | all-MiniLM-L6-v2 (HuggingFace) |
| Vector Database | FAISS |
| RAG Framework | LangChain |
| Backend | FastAPI |
| Frontend | React + Vite |
| Styling | Tailwind CSS |
| Web Search | DuckDuckGo (`ddgs`) |
| Answer Rendering | react-markdown + remark-gfm |
| Streaming | NDJSON |
| Deployment | Hugging Face Spaces (Docker) |
| Language | Python |

---

# 📂 Project Structure

```text
Hybrid-RAG-System/
│
├── api.py
├── main.py
├── Dockerfile
├── requirements.txt
├── pyproject.toml
├── README.md
│
├── uploaded_files/
├── faiss_index_uploaded/
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── lib/
│   │   │   └── api.js
│   │   └── main.jsx
│   │
│   ├── package.json
│   ├── vite.config.js
│   └── index.html
│
└── screenshots/
```

---

# 📸 Screenshots

## 💬 Chat Interface

![Hybrid RAG Chat UI](https://raw.githubusercontent.com/Haider4300/Hybrid_RAG_AI-System/main/screenshots/screenshotschat-ui.png)

---

# ⚙️ Installation & Setup (Local Development)

---

## 1️⃣ Prerequisites

Install the following:

- Python 3.11+
- Node.js 18+
- A free Groq API key (below)

---

## 🔑 Get Free Groq API Key

1. Go to [console.groq.com](https://console.groq.com)
2. Sign up for free (no credit card needed)
3. Click **API Keys** → **Create API Key**
4. Create a `.env` file in the project root:

```text
GROQ_API_KEY=gsk_your_key_here
# optional: use a different Groq model
# GROQ_MODEL=openai/gpt-oss-120b
```

Never commit `.env` (it is already in `.gitignore`).

---

## 2️⃣ Install Backend Dependencies

```bash
pip install -r requirements.txt
```

Or using `uv` (recommended):

```bash
uv sync
```

---

## 3️⃣ Install Frontend Dependencies

```bash
cd frontend
npm install
```

---

# ▶️ Run The Application

## Backend

```bash
python api.py
```

Runs on:

```text
http://localhost:8000
```

## Frontend

```bash
cd frontend
npm run dev
```

Runs on:

```text
http://localhost:5173
```

---

# 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Health check |
| POST | `/api/query` | Standard query |
| POST | `/api/query/stream` | Streaming query |
| POST | `/api/documents/upload` | Upload document (form field `chat_id` links it to a chat) |
| GET | `/api/documents?chat_id=…` | List a chat's documents |
| GET | `/api/documents/{id}/status` | Indexing status |
| DELETE | `/api/documents/{id}` | Delete document |
| GET | `/api/chats` | List chats |
| POST | `/api/chats` | Create chat |
| GET | `/api/chats/{id}` | Get chat history |
| PATCH | `/api/chats/{id}/title` | Rename chat |
| DELETE | `/api/chats/{id}` | Delete chat (and its documents) |

---

# 🌐 Deployment

## Hugging Face Spaces (Live)

This project is deployed on Hugging Face Spaces using Docker.

[![Live Demo](https://img.shields.io/badge/🤗%20Hugging%20Face-Live%20Demo-blue)](https://huggingface.co/spaces/Haider4300/hybrid-rag-system)

**Environment variable required in HF Space Settings → Variables and secrets:**

```text
GROQ_API_KEY=gsk_your_key_here      (secret, required)
GROQ_MODEL=openai/gpt-oss-120b      (variable, optional)
```

**Notes**
- The free Space's disk is wiped on every restart, so uploaded documents and chats need to be uploaded again after a restart or rebuild.
- If the Space shows *"Scheduling failure: unable to schedule"*, the code never started; use **Settings → Restart this Space**.

---

# 📈 Current Capabilities

✅ Hybrid AI Routing  
✅ Semantic Document Retrieval  
✅ Streaming LLM Responses  
✅ Persistent Conversations  
✅ Context-Aware Follow-Ups  
✅ Real-Time Web Search  
✅ Multi-Document Support  
✅ Per-Chat Documents  
✅ Markdown Tables & Lists in Answers  
✅ Full-Stack AI Architecture  
✅ Docker Deployment  
✅ Hugging Face Spaces Hosting  

---

# 🚀 Future Improvements

Planned future enhancements:

- Redis caching
- PostgreSQL integration
- Authentication system
- Hybrid dense+sparse retrieval
- LangGraph workflows
- Multi-modal document support
- Voice assistant integration
- GPU inference optimization
- Agentic tool calling
- Long-term memory across chats
- Persistent storage for uploads on Hugging Face

---

# 🧪 Example Workflow

```text
User uploads PDF in a chat
        │
        ▼
Document indexed into FAISS (linked to that chat)
        │
        ▼
User asks question
        │
        ▼
Query Router detects DOCUMENT route
        │
        ▼
Relevant chunks retrieved (from this chat's documents only)
        │
        ▼
Chunks injected into LLM prompt
        │
        ▼
LLM generates contextual answer
        │
        ▼
Answer returned with citations
```

---

# 📝 Recent Updates (December 2026)

- **LLM:** switched from `llama-3.1-8b-instant` (retired by Groq on 16 Aug 2026) to `openai/gpt-oss-20b`; the model is now configurable with `GROQ_MODEL`.
- **Web search:** fixed the `ddgs` package, added retries, dated news results, today's date in prompts, follow-up query rewriting and source links.
- **Routing:** better detection of document questions ("docs", "both", "references?") and of follow-ups; conversation memory added.
- **Documents:** each chat has its own documents; deleted or old files no longer appear in answers; reference lists no longer pollute normal answers.
- **UI:** answers render Markdown (tables, lists, bold); the document list stays correct after refresh.

---

# 👨‍💻 Author

## Ali Haider

Focused on:
- Retrieval-Augmented Generation (RAG)
- AI Engineering
- Machine Learning
- NLP Systems
- Full-Stack AI Applications
- Computer Vision

----

# 📜 License

Internal project. All rights reserved by the author.

---
