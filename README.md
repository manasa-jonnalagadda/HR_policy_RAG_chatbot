# 🏢 HR Policy RAG Chatbot

A conversational AI assistant for company HR policies, powered by **LangChain** and **Google Gemini**. Ask questions about leave, IT support, benefits, and general company policies — grounded entirely in your official documents.

---

## 🌟 Key Features

- **Markdown-Header-Aware Ingestion** — Chunks are classified and tagged with departments (`leave`, `it`, `benefits`, `general`) based on the nearest markdown heading (e.g. `## Leave`), rather than simple filename tagging.
- **Incremental & Idempotent Ingestion** — Generates stable chunk IDs using `SHA-256(file_path + chunk_index)`. Re-running ingestion is fast and prevents duplicate entries.
- **Flexible CLI Ingest** — Supports full-scan indexing, single-file loading via `python ingest.py --file path/to/doc.md`, and complete database rebuilds via `python ingest.py --reset`.
- **Streamlit File Uploader** — Drag-and-drop your company PDFs, DOCX, TXT, or MD documents directly within the UI sidebar to instantly add them to the knowledge base.
- **Smart Query Routing** — Automatically detects the department of your question and applies Chroma DB metadata filtering, with a manual override selector in the UI.
- **API Connection Test** — Features a sidebar status panel and test button to verify your Gemini API key and model connectivity instantly.
- **Automatic API Retries** — Ingestion and retrieval chains feature robust retry logic with exponential backoff to handle transient `500`, `503`, and `429 (Rate Limit)` API errors.
- **Source Transparency** — Every response displays expandable source cards detailing the document name, section, and text snippet used to answer the question.

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| **LLM** | `ChatGoogleGenerativeAI` (`gemini-flash-latest`) |
| **Embeddings** | `GoogleGenerativeAIEmbeddings` (`models/gemini-embedding-001`) |
| **Vector Database** | Chroma (persistent local) |
| **Orchestration** | LangChain LCEL |
| **User Interface** | Streamlit |

---

## 📁 Project Structure

```text
HR policy RAG application/
├── data/                  # Drop your PDF, DOCX, MD, TXT policy files here
├── chroma_db/             # Local database storage directory (auto-created)
├── ingest.py              # Documents ingestion & incremental update pipeline
├── chain.py               # Retrieval-Augmented Generation chain logic
├── app.py                 # Streamlit web application & user interface
├── requirements.txt       # Python dependencies
├── .env.template          # Template for setting up environment variables
├── .gitignore             # Configured to prevent committing credentials/caches
└── README.md              # Documentation
```

---

## 🚀 Setup & Installation

### 1. Prerequisites

- Python 3.10 or higher
- A Google Gemini API key — get one free at [Google AI Studio](https://aistudio.google.com/app/apikey)

### 2. Configure Environment Variables

Create a `.env` file in the root of the project directory (copy `.env.template` or write it manually):

```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

### 3. Install Dependencies

Ensure your virtual environment is activated, then run:

```bash
pip install -r requirements.txt
```

### 4. Build the Knowledge Base

To populate the vector database with the sample documents in the `data/` folder, run:

```bash
python ingest.py
```

*Note: Use `python ingest.py --reset` to clear and rebuild the database if document files or structure changes.*

### 5. Launch the Application

Start the Streamlit development server:

```bash
python -m streamlit run app.py
```

Open your browser at **http://localhost:8501** to start asking questions!

---

## 📂 Ingestion Command Line Interface (CLI)

The ingestion pipeline supports modular operations:

```bash
# Ingest all documents from the data/ folder (skips duplicates)
python ingest.py

# Ingest a single new document
python ingest.py --file data/new_policy_update.pdf

# Clear the database and re-ingest all documents from scratch
python ingest.py --reset
```

---

## 💬 Sample Questions to Try

- **Leave & Vacation:** *"How many vacation days do I get?"* or *"What is the policy for parental leave?"*
- **IT & Security:** *"How do I set up a secure password?"* or *"What are the steps to connect to the corporate VPN?"*
- **Benefits & Salary:** *"Does the company offer a 401(k) match?"* or *"What health insurance options are available?"*
- **General Policies:** *"What is the process for reporting code of conduct violations?"*
