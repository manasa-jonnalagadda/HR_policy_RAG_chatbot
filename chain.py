"""
chain.py - LCEL Conversational RAG Chain for HR Policy Chatbot
==============================================================
Builds a LangChain LCEL chain that:
  1. Reformulates the user question using chat history (standalone query).
  2. Routes the query to the correct department filter using keyword matching
     (or uses the manual override from the UI).
  3. Retrieves top-k relevant document chunks from Chroma with optional
     metadata filtering by department.
  4. Constructs a prompt with context + chat history and calls Gemini.
  5. Returns the answer text AND the source documents list.

Metadata Filtering Explained:
------------------------------
Chroma supports a `where` filter on vector searches:
    vectorstore.similarity_search(query, k=4, filter={"department": "leave"})

This restricts the search to ONLY those document chunks whose metadata
field `department` equals "leave". This is set at ingest time when
each chunk is tagged by detect_section_from_text() or MarkdownHeaderTextSplitter.

The query router (route_query) returns a department string or None.
  - If router returns "leave" → filter={"department": "leave"}
  - If router returns None    → no filter (search all departments)
  - If UI passes "general"   → filter={"department": "general"}
"""

import os
import time
from typing import Optional

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from pathlib import Path

load_dotenv()


# ---------------------------------------------------------------------------
# Retry helper — wraps any callable with exponential backoff
# ---------------------------------------------------------------------------

# Error classification table: maps a string fragment found in the exception
# message to (base_wait_seconds, label).
# Checked in order — first match wins.
_RETRY_TABLE = [
    ("429",                (60, "Rate limited (429) — quota exceeded")),
    ("resource_exhausted", (60, "ResourceExhausted — quota exceeded")),
    ("503",                (4,  "Service unavailable (503) — transient")),
    ("unavailable",        (4,  "Unavailable — transient")),
    ("500",                (2,  "Internal server error (500) — transient")),
    ("internal",           (2,  "Internal error — transient")),
]

# Never retry these — retrying auth/bad-request errors wastes time.
_NO_RETRY_FRAGMENTS = (
    "401", "403", "400",
    "api_key", "permission", "unauthenticated", "invalid_argument",
)


def _call_with_retry(fn, *args, max_retries: int = 3, **kwargs):
    """
    Calls fn(*args, **kwargs) and retries up to max_retries times on
    transient Google API errors: 429, 500, 503.

    Error-specific backoff strategy
    ─────────────────────────────────────────────────────────────────────
    Error               Base wait   Schedule (3 attempts)
    ─────────────────── ─────────── ────────────────────────────────────
    429 / quota          60 s       60s → 120s → 180s  (linear)
    503 / unavailable     4 s        4s →   8s →  16s  (exponential)
    500 / internal        2 s        2s →   4s →   8s  (exponential)
    ─────────────────── ─────────── ────────────────────────────────────

    Hard-fails immediately on auth/permission errors (401, 403, 400)
    since retrying will never help for those.
    """
    last_exc: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            err_str = str(e).lower()

            # Hard-fail on auth / bad-request errors — no point retrying
            if any(frag in err_str for frag in _NO_RETRY_FRAGMENTS):
                print(f"[chain] Non-retryable error ({e.__class__.__name__}): {e}")
                raise

            # Identify error type and base wait
            base_wait = 2      # fallback for unknown transient errors
            label = f"Unknown transient error: {e}"
            for fragment, (bw, lbl) in _RETRY_TABLE:
                if fragment in err_str:
                    base_wait, label = bw, lbl
                    break

            last_exc = e

            if attempt < max_retries:
                if base_wait >= 60:
                    # Rate-limit errors: linear scale to respect quota windows
                    wait = base_wait * attempt          # 60s, 120s, 180s
                else:
                    # Transient server errors: exponential backoff
                    wait = base_wait * (2 ** (attempt - 1))  # 2/4s → 4/8s → 8/16s

                print(
                    f"[chain] Attempt {attempt}/{max_retries} failed — {label}. "
                    f"Retrying in {wait:.0f}s..."
                )
                time.sleep(wait)
            else:
                print(f"[chain] All {max_retries} attempts failed. Last error: {e}")

    raise last_exc


# ---------------------------------------------------------------------------
# API connection test — call this from the UI to verify the key works
# ---------------------------------------------------------------------------

def test_api_connection() -> tuple[bool, str]:
    """
    Tests if the GOOGLE_API_KEY is valid, can access the embedding model
    (models/gemini-embedding-001), and can invoke the Gemini LLM.

    Returns (success: bool, message: str).
    """
    messages = []
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        return False, "GOOGLE_API_KEY is not set in .env"

    # --- Test 1: Google embeddings ---
    try:
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=api_key,
        )
        result = embeddings.embed_query("connection test")
        if result and len(result) > 0:
            messages.append("✓ Google embeddings OK")
        else:
            return False, "Google embedding returned empty result."
    except Exception as e:
        err = str(e)
        if "401" in err or "unauthenticated" in err.lower():
            return False, f"Google embeddings failed (401 Invalid Key): {err}"
        elif "403" in err or "permission" in err.lower():
            return False, f"Google embeddings failed (403 Permission Denied): {err}"
        else:
            return False, f"Google embeddings failed: {err}"

    # --- Test 2: Gemini LLM ---
    try:
        llm = ChatGoogleGenerativeAI(
            model="gemini-flash-latest",
            temperature=0,
            google_api_key=api_key,
        )
        resp = llm.invoke("Reply with exactly: OK")
        if resp:
            messages.append("✓ Gemini LLM OK")
    except Exception as e:
        err = str(e)
        if "401" in err or "unauthenticated" in err.lower():
            messages.append(f"✗ Gemini LLM — Invalid API key (401): {err}")
        elif "403" in err or "permission" in err.lower():
            messages.append(f"✗ Gemini LLM — Permission denied (403): {err}")
        elif "500" in err or "503" in err:
            messages.append(f"✗ Gemini LLM — Server error (transient): {err}")
        else:
            messages.append(f"✗ Gemini LLM error: {err}")
        return False, " | ".join(messages)

    return True, " | ".join(messages)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CHROMA_DIR = str(Path(__file__).parent / "chroma_db")
COLLECTION_NAME = "hr_policies"
TOP_K = 5  # Number of document chunks to retrieve

# ---------------------------------------------------------------------------
# Department keyword routing map
# Same keywords as ingest.py — changing here does NOT affect stored metadata.
# ---------------------------------------------------------------------------
ROUTE_KEYWORDS: dict[str, list[str]] = {
    "leave": [
        "leave", "vacation", "annual leave", "sick day", "sick leave",
        "pto", "time off", "holiday", "parental", "maternity",
        "paternity", "bereavement",
    ],
    "it": [
        "laptop", "software", "vpn", "password", "hardware",
        "network", "it support", "helpdesk", "help desk",
        "device", "computer", "tech support", "mfa", "account locked",
    ],
    "benefits": [
        "insurance", "401k", "salary", "medical", "dental",
        "vision", "retirement", "health plan", "benefits", "wellness",
        "gym", "tuition", "espp", "disability",
    ],
}


def route_query(question: str) -> Optional[str]:
    """
    Keyword-based query router.

    Scans the user's question (lowercased) for department-specific terms.
    Returns the matched department string or None (no filter = search all).

    Priority: leave → it → benefits → None
    """
    lower = question.lower()
    for dept, keywords in ROUTE_KEYWORDS.items():
        if any(kw in lower for kw in keywords):
            return dept
    return None


# ---------------------------------------------------------------------------
# Shared embedding loader (Google Gemini model)
# ---------------------------------------------------------------------------

def _get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """
    Returns GoogleGenerativeAIEmbeddings configured with the env API key.
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("GOOGLE_API_KEY is not set in environment / .env file.")
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key,
    )


# ---------------------------------------------------------------------------
# Build the retriever (with optional metadata filter)
# ---------------------------------------------------------------------------

def get_retriever(department_filter: Optional[str] = None):
    """
    Returns a Chroma retriever configured with an optional department filter.

    Args:
        department_filter: One of "leave", "it", "benefits", "general", or None.
                           If None, no metadata filter is applied.
    """
    embeddings = _get_embeddings()

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )

    search_kwargs: dict = {"k": TOP_K}
    if department_filter:
        # Chroma metadata filter: restrict search to the given department.
        # This is the key mechanism that prevents cross-department noise.
        search_kwargs["filter"] = {"department": department_filter}

    return vectorstore.as_retriever(search_kwargs=search_kwargs)


# ---------------------------------------------------------------------------
# Format helpers
# ---------------------------------------------------------------------------

def format_docs(docs: list[Document]) -> str:
    """Formats retrieved document chunks into a single context string."""
    parts = []
    for i, doc in enumerate(docs, 1):
        src = doc.metadata.get("source", "unknown")
        section = doc.metadata.get("section", "")
        header = f"[{i}] Source: {src}" + (f" | Section: {section}" if section else "")
        parts.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def format_history(chat_history: list) -> list:
    """Converts raw history tuples/dicts to LangChain message objects."""
    messages = []
    for entry in chat_history:
        if isinstance(entry, (HumanMessage, AIMessage)):
            messages.append(entry)
        elif isinstance(entry, dict):
            role = entry.get("role", "human")
            content = entry.get("content", "")
            if role == "human":
                messages.append(HumanMessage(content=content))
            else:
                messages.append(AIMessage(content=content))
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            messages.append(HumanMessage(content=entry[0]))
            messages.append(AIMessage(content=entry[1]))
    return messages


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

# Prompt 1: Reformulate the question given history to a standalone query.
# This ensures retrieval works correctly for follow-up questions like
# "What about for sick days?" without needing the full history.
CONDENSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given the conversation history and a follow-up question, "
            "rephrase the follow-up question to be a complete standalone question. "
            "Do NOT answer — only rephrase. If no history exists, return the question as-is.",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ]
)

# Prompt 2: Answer using the retrieved context.
QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an HR assistant for Acme Corp. Answer ONLY using the provided context below.

Rules:
- If the answer is not in the context, say: "I don't have that information in the provided documents. Please contact HR at hr@acmecorp.com for assistance."
- Always cite your source: mention the document name and section at the end of your answer.
- Be concise, professional, and helpful.
- Do not make up any information not present in the context.

Context:
{context}""",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ]
)


# ---------------------------------------------------------------------------
# Main chain builder
# ---------------------------------------------------------------------------

def build_chain(department_override: Optional[str] = None):
    """
    Builds and returns the full LCEL RAG chain.

    The chain accepts a dict with:
      - "question": str              → The user's current message
      - "chat_history": list         → Prior conversation turns
      - "department_override": str   → UI manual filter ("Auto", "leave", etc.)

    Returns a dict:
      - "answer": str                → The Gemini-generated answer
      - "source_documents": list     → Retrieved Document objects with metadata

    department_override logic:
      "Auto" or None → use route_query() on the (rephrased) standalone question
      "leave" | "it" | "benefits" | "general" → use that filter directly
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("GOOGLE_API_KEY is not set in environment / .env file.")

    llm = ChatGoogleGenerativeAI(
        model="gemini-flash-latest",
        temperature=0,
        google_api_key=api_key,
    )

    def run_chain(inputs: dict) -> dict:
        question = inputs["question"]
        chat_history = inputs.get("chat_history", [])
        dept_override = inputs.get("department_override", department_override)

        formatted_history = format_history(chat_history)

        # Step 1: Condense question + history into a standalone query
        if formatted_history:
            condense_chain = CONDENSE_PROMPT | llm | StrOutputParser()
            standalone_question = _call_with_retry(
                condense_chain.invoke,
                {"question": question, "chat_history": formatted_history},
            )
        else:
            standalone_question = question

        # Step 2: Determine the department filter
        if dept_override and dept_override.lower() not in ("auto", "none", ""):
            department = dept_override.lower()
        else:
            department = route_query(standalone_question)

        # Step 3: Retrieve relevant chunks (with retry for embedding 500s)
        retriever = get_retriever(department_filter=department)
        source_docs = _call_with_retry(retriever.invoke, standalone_question)

        # Step 4: Format context and call the QA chain (with retry)
        context = format_docs(source_docs)
        qa_chain = QA_PROMPT | llm | StrOutputParser()
        answer = _call_with_retry(
            qa_chain.invoke,
            {
                "question": standalone_question,
                "context": context,
                "chat_history": formatted_history,
            },
        )

        return {
            "answer": answer,
            "source_documents": source_docs,
            "department_used": department or "all",
            "standalone_question": standalone_question,
        }

    return RunnableLambda(run_chain)


# ---------------------------------------------------------------------------
# Quick test (run directly: python chain.py)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    chain = build_chain()
    result = chain.invoke(
        {
            "question": "How many vacation days do I get per year?",
            "chat_history": [],
            "department_override": "Auto",
        }
    )
    print("ANSWER:", result["answer"])
    print("\nSOURCES USED:")
    for doc in result["source_documents"]:
        print(f"  - {doc.metadata.get('source')} | {doc.metadata.get('section')}")
    print(f"\nDepartment filter applied: {result['department_used']}")
