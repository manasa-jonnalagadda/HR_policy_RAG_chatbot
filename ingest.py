"""
ingest.py - Document Ingestion Pipeline for HR Policy RAG Chatbot
=================================================================
Loads .md, .txt, .pdf, .docx files from /data, splits them into
chunks, attaches metadata (department, doc_type, section, source),
generates embeddings via GoogleGenerativeAIEmbeddings
(models/gemini-embedding-001), and persists to a Chroma vector DB.

Department Classification Strategy (per-chunk):
  1. For markdown files, MarkdownHeaderTextSplitter is used first.
     The resulting splits carry header values (Header1, Header2, etc.)
     We inspect those header values for department keywords.
  2. For non-markdown files (PDF, DOCX, TXT), we look for heading-like
     lines in the page content using regex patterns.
  3. As a final fallback, we inspect the source filename.

This ensures that a file like faq.md — which has sections for
## Leave, ## IT, ## Benefits, ## General — correctly tags each
chunk with its own department, rather than one label for the whole file.

Incremental Ingestion:
  - The Chroma DB at ./chroma_db is opened if it already exists;
    it is only created fresh when the directory is absent.
  - Every chunk receives a stable, deterministic ID computed as:
        SHA-256(absolute_file_path + ":" + str(chunk_index))
    This means re-running ingestion on an unchanged file is fully
    idempotent — the upsert simply overwrites the same vectors.
    New files add new IDs; deleted files leave their old vectors
    in place (use --reset to wipe and rebuild from scratch).

CLI usage:
  python ingest.py                          # ingest all files in /data
  python ingest.py --file path/to/doc.md   # ingest a single file
  python ingest.py --reset                  # wipe DB then ingest all
"""

import argparse
import hashlib
import os
import re
import logging
import shutil
import time
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent / "data"
CHROMA_DIR = str(Path(__file__).parent / "chroma_db")
COLLECTION_NAME = "hr_policies"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# Markdown header levels to split on
HEADERS_TO_SPLIT = [
    ("#", "Header1"),
    ("##", "Header2"),
    ("###", "Header3"),
]

# Google Generative AI Embeddings
def _get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Returns GoogleGenerativeAIEmbeddings configured with the env API key."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("GOOGLE_API_KEY is not set in environment / .env file.")
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key,
    )

# ---------------------------------------------------------------------------
# Department & doc_type keyword maps
# ---------------------------------------------------------------------------
DEPARTMENT_KEYWORDS: dict[str, list[str]] = {
    "leave": [
        "leave", "vacation", "annual leave", "sick", "pto",
        "holiday", "parental", "maternity", "paternity", "bereavement",
        "time off", "time-off",
    ],
    "it": [
        "it", "laptop", "software", "vpn", "password", "hardware",
        "network", "security", "device", "computer", "tech",
        "helpdesk", "help desk", "account", "mfa", "data",
    ],
    "benefits": [
        "benefit", "insurance", "401k", "salary", "medical", "dental",
        "vision", "retirement", "health", "wellness", "gym",
        "tuition", "espp", "disability", "life insurance",
    ],
    "general": [],  # catch-all — assigned when nothing else matches
}

DOC_TYPE_KEYWORDS: dict[str, list[str]] = {
    "faq": ["faq", "frequently asked", "q&a", "question"],
    "handbook": ["handbook", "guide", "onboarding", "welcome"],
    "policy": ["policy", "procedure", "guideline", "rule"],
}


# ---------------------------------------------------------------------------
# Helper: stable chunk ID for deduplication
# ---------------------------------------------------------------------------

def make_chunk_id(file_path: Path, chunk_index: int) -> str:
    """
    Generates a stable, deterministic ID for a document chunk.

    ID = first 16 hex chars of SHA-256("<absolute_path>:<chunk_index>").

    Properties:
      - Same file + same index always → same ID (idempotent upsert).
      - Different file OR different index → different ID (no collisions).
      - If a file is re-chunked into a different number of chunks
        (e.g. after editing), old extra IDs remain orphaned in the DB.
        Use --reset to do a full rebuild in that case.
    """
    raw = f"{file_path.resolve()}:{chunk_index}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Helper: open or create the Chroma vector store
# ---------------------------------------------------------------------------

def get_or_create_vectorstore(
    embeddings: GoogleGenerativeAIEmbeddings,
) -> Chroma:
    """
    Opens the existing Chroma collection if ./chroma_db exists,
    otherwise creates a new one. Never recreates from scratch unless
    the caller explicitly deleted the directory first (--reset flag).
    """
    db_path = Path(CHROMA_DIR)
    verb = "Opening existing" if db_path.exists() else "Creating new"
    logger.info(f"{verb} Chroma DB at: {CHROMA_DIR}")
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )


# ---------------------------------------------------------------------------
# Retry helper — wraps embedding calls with exponential backoff
# ---------------------------------------------------------------------------

# Retryable HTTP status codes and their string representations as reported
# by the Google Generative AI SDK.
_RETRYABLE_CODES: dict[str, tuple[int, str]] = {
    # code : (base_wait_seconds, label)
    "429": (60,  "Rate limited (429) — quota exceeded"),
    "500": (2,   "Internal server error (500) — transient"),
    "503": (4,   "Service unavailable (503) — transient"),
    "resource_exhausted": (60, "ResourceExhausted — quota exceeded"),
    "unavailable":        (4,  "Unavailable — transient"),
}

_NO_RETRY_CODES = ("401", "403", "400", "api_key", "permission",
                   "unauthenticated", "invalid_argument")


def _embed_with_retry(
    embed_fn,
    texts: list[str],
    max_retries: int = 3,
) -> list[list[float]]:
    """
    Calls embed_fn(texts) with up to max_retries retries on transient
    Google API errors.

    Error-specific backoff strategy:
      - 429 / ResourceExhausted : wait 60s × attempt (respect rate limits)
      - 500 / Internal          : wait 2s × 2^(attempt-1)  (2s, 4s, 8s)
      - 503 / Unavailable       : wait 4s × 2^(attempt-1)  (4s, 8s, 16s)

    Raises immediately on auth/permission errors (401, 403) since
    retrying will never help for those.
    """
    last_exc: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            return embed_fn(texts)
        except Exception as exc:
            err_str = str(exc).lower()

            # Hard-fail immediately on auth/permission errors
            if any(code in err_str for code in _NO_RETRY_CODES):
                logger.error(f"[ingest] Non-retryable error: {exc}")
                raise

            # Identify which retryable error this is
            matched_label = None
            base_wait = 2  # default fallback
            for code, (bw, label) in _RETRYABLE_CODES.items():
                if code in err_str:
                    matched_label = label
                    base_wait = bw
                    break

            if matched_label is None:
                # Unknown error — still retry but treat as transient
                matched_label = f"Unknown error: {exc}"

            last_exc = exc

            if attempt < max_retries:
                if base_wait >= 60:
                    # Rate-limit: linear scale (60s, 120s, 180s)
                    wait = base_wait * attempt
                else:
                    # Server error: exponential (2s/4s → 4s/8s → 8s/16s)
                    wait = base_wait * (2 ** (attempt - 1))

                logger.warning(
                    f"[ingest] Attempt {attempt}/{max_retries} failed — "
                    f"{matched_label}. Retrying in {wait}s..."
                )
                time.sleep(wait)
            else:
                logger.error(
                    f"[ingest] All {max_retries} embedding attempts failed. "
                    f"Last error: {exc}"
                )

    raise last_exc


# ---------------------------------------------------------------------------
# Helper: upsert chunks into Chroma with dedup
# ---------------------------------------------------------------------------

def upsert_documents(
    vectorstore: Chroma,
    docs: list[Document],
    file_path: Path,
) -> tuple[int, int]:
    """
    Upserts chunks into Chroma using stable IDs.

    For each chunk:
      - Compute a deterministic ID from file_path + chunk_index.
      - Call vectorstore._collection.upsert() which inserts new vectors
        and silently overwrites existing ones with the same ID.

    Returns (total_chunks, new_or_updated_count).

    Why upsert over add?
      chroma add() raises DuplicateIDError on existing IDs.
      chroma upsert() is idempotent: same ID + same content = no-op
      at the data level, but embeddings are recomputed. This keeps
      logic simple without requiring a pre-check against stored IDs.

    Embedding calls are wrapped with _embed_with_retry() so transient
    429 / 500 / 503 errors are retried before failing.
    """
    if not docs:
        return 0, 0

    ids = [make_chunk_id(file_path, i) for i in range(len(docs))]
    texts = [doc.page_content for doc in docs]
    metadatas = [doc.metadata for doc in docs]

    # Identify which IDs already exist so we can report new vs updated
    existing = set(vectorstore._collection.get(ids=ids)["ids"])
    new_count = sum(1 for i in ids if i not in existing)

    # Embed with retry — protects against transient 429/500/503 errors
    logger.info(f"  Embedding {len(texts)} chunk(s) (with retry protection)...")
    embeddings_list = _embed_with_retry(
        vectorstore._embedding_function.embed_documents,
        texts,
    )

    vectorstore._collection.upsert(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings_list,
    )
    return len(docs), new_count


# ---------------------------------------------------------------------------
# Helper: classify department from a text string (header or filename)
# ---------------------------------------------------------------------------
def classify_department(text: str) -> str:
    """
    Returns the department label for a given text string.
    Checks department keyword lists in priority order:
    leave → it → benefits → general.
    """
    lower = text.lower()
    for dept, keywords in DEPARTMENT_KEYWORDS.items():
        if dept == "general":
            continue
        if any(kw in lower for kw in keywords):
            return dept
    return "general"


def classify_doc_type(filename: str) -> str:
    """Returns the doc_type label for a given filename."""
    lower = filename.lower()
    for doc_type, keywords in DOC_TYPE_KEYWORDS.items():
        if any(kw in lower for kw in keywords):
            return doc_type
    return "policy"


# ---------------------------------------------------------------------------
# Helper: extract the most specific section label from header metadata
# ---------------------------------------------------------------------------
def extract_section_from_headers(metadata: dict) -> str:
    """
    Given metadata keys like Header1, Header2, Header3,
    returns the most specific (deepest) non-empty header value.
    """
    for key in ["Header3", "Header2", "Header1"]:
        val = metadata.get(key, "").strip()
        if val:
            return val
    return "Introduction"


def classify_dept_from_headers(metadata: dict) -> Optional[str]:
    """
    Inspects Header1, Header2, Header3 values in the metadata dict
    to determine department. Returns None if no header present.
    """
    for key in ["Header2", "Header1", "Header3"]:
        val = metadata.get(key, "").strip()
        if val:
            dept = classify_department(val)
            if dept != "general":
                return dept
            # Even if "general" we still return it — it means the heading
            # explicitly said General (e.g., ## General section)
            if "general" in val.lower():
                return "general"
    return None


# ---------------------------------------------------------------------------
# Helper: detect heading-like lines in plain text (for non-markdown files)
# ---------------------------------------------------------------------------
HEADING_PATTERN = re.compile(
    r"^(?:#{1,3}\s+.+|[A-Z][A-Z\s]{4,}[A-Z]:?\s*$)",
    re.MULTILINE,
)


def detect_section_from_text(text: str) -> tuple[str, str]:
    """
    For non-markdown documents, scans the text for heading-like patterns.
    Returns (section_title, department).
    Falls back to ('Introduction', 'general').
    """
    matches = HEADING_PATTERN.findall(text[:500])  # Scan only the start
    if matches:
        heading = matches[0].strip().lstrip("#").strip()
        return heading, classify_department(heading)
    return "Introduction", "general"


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_markdown(file_path: Path) -> list[Document]:
    """
    Loads a markdown file using MarkdownHeaderTextSplitter so that each
    split carries header metadata (Header1, Header2, Header3).
    Then further splits with RecursiveCharacterTextSplitter.
    Metadata is enriched per-split.
    """
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT,
        strip_headers=False,  # Keep headers in content for context
    )
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    raw_text = file_path.read_text(encoding="utf-8")
    header_splits = splitter.split_text(raw_text)

    filename = file_path.name
    doc_type = classify_doc_type(filename)
    final_docs: list[Document] = []

    for split in header_splits:
        # --- Determine section & department from the split's header metadata ---
        section = extract_section_from_headers(split.metadata)

        # Try to classify via headers first; if that returns None, fall back
        dept_from_header = classify_dept_from_headers(split.metadata)
        if dept_from_header is not None:
            department = dept_from_header
        else:
            # Fallback: classify from filename
            department = classify_department(filename)

        # Further split large sections into retrieval-sized chunks
        sub_chunks = text_splitter.split_documents([split])

        for chunk in sub_chunks:
            chunk.metadata.update(
                {
                    "source": filename,
                    "department": department,
                    "doc_type": doc_type,
                    "section": section,
                }
            )
            final_docs.append(chunk)

    return final_docs


def load_pdf(file_path: Path) -> list[Document]:
    """Loads PDF pages and splits each page into chunks."""
    loader = PyPDFLoader(str(file_path))
    pages = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    filename = file_path.name
    doc_type = classify_doc_type(filename)
    # Base department from filename (heading-based detection happens below)
    base_dept = classify_department(filename)

    chunks = text_splitter.split_documents(pages)
    for chunk in chunks:
        section, dept_from_text = detect_section_from_text(chunk.page_content)
        department = dept_from_text if dept_from_text != "general" else base_dept
        chunk.metadata.update(
            {
                "source": filename,
                "department": department,
                "doc_type": doc_type,
                "section": section,
            }
        )
    return chunks


def load_docx(file_path: Path) -> list[Document]:
    """Loads DOCX files and splits into chunks."""
    loader = Docx2txtLoader(str(file_path))
    pages = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    filename = file_path.name
    doc_type = classify_doc_type(filename)
    base_dept = classify_department(filename)

    chunks = text_splitter.split_documents(pages)
    for chunk in chunks:
        section, dept_from_text = detect_section_from_text(chunk.page_content)
        department = dept_from_text if dept_from_text != "general" else base_dept
        chunk.metadata.update(
            {
                "source": filename,
                "department": department,
                "doc_type": doc_type,
                "section": section,
            }
        )
    return chunks


def load_txt(file_path: Path) -> list[Document]:
    """Loads plain-text files and splits into chunks."""
    loader = TextLoader(str(file_path), encoding="utf-8")
    pages = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    filename = file_path.name
    doc_type = classify_doc_type(filename)
    base_dept = classify_department(filename)

    chunks = text_splitter.split_documents(pages)
    for chunk in chunks:
        section, dept_from_text = detect_section_from_text(chunk.page_content)
        department = dept_from_text if dept_from_text != "general" else base_dept
        chunk.metadata.update(
            {
                "source": filename,
                "department": department,
                "doc_type": doc_type,
                "section": section,
            }
        )
    return chunks


# ---------------------------------------------------------------------------
# Main ingestion
# ---------------------------------------------------------------------------

LOADER_MAP = {
    ".md": load_markdown,
    ".txt": load_txt,
    ".pdf": load_pdf,
    ".docx": load_docx,
}


def _load_file(file_path: Path) -> list[Document]:
    """Dispatch a single file to the appropriate loader."""
    ext = file_path.suffix.lower()
    loader_fn = LOADER_MAP.get(ext)
    if loader_fn is None:
        raise ValueError(f"Unsupported file type: {ext}")
    return loader_fn(file_path)


def ingest(
    files: Optional[list[Path]] = None,
    data_dir: Path = DATA_DIR,
    reset: bool = False,
) -> None:
    """
    Incremental ingestion entry point.

    Args:
        files:    If provided, ingest only these specific files.
                  If None, scan data_dir for all supported files.
        data_dir: Directory to scan when files is None.
        reset:    If True, delete ./chroma_db before ingesting so the
                  DB is rebuilt completely from scratch.

    Deduplication strategy:
        Each chunk gets a stable ID: SHA-256(file_path + chunk_index).
        Chroma's upsert() is called — existing IDs are overwritten
        (idempotent), new IDs are inserted. This means re-running on
        an unchanged file is safe and fast.
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY is not set. Please add it to your .env file."
        )

    # --- Optional full reset ---
    if reset:
        db_path = Path(CHROMA_DIR)
        if db_path.exists():
            logger.warning(f"--reset: deleting existing DB at {CHROMA_DIR}")
            try:
                shutil.rmtree(db_path)
            except PermissionError:
                logger.error(
                    f"PermissionError: Could not delete the database directory at '{CHROMA_DIR}' "
                    f"because it is being used by another process.\n"
                    f"👉 Please STOP your Streamlit app (press Ctrl+C in the terminal where it's running) "
                    f"and then run this command again."
                )
                import sys
                sys.exit(1)

    # --- Determine which files to process ---
    if files:
        target_files = [Path(f).resolve() for f in files]
        for f in target_files:
            if not f.exists():
                raise FileNotFoundError(f"File not found: {f}")
            if f.suffix.lower() not in LOADER_MAP:
                raise ValueError(
                    f"Unsupported file type '{f.suffix}'. "
                    f"Supported: {list(LOADER_MAP.keys())}"
                )
        logger.info(f"Single-file mode: processing {len(target_files)} file(s).")
    else:
        target_files = [
            f
            for ext in LOADER_MAP
            for f in sorted(data_dir.glob(f"*{ext}"))
        ]
        logger.info(f"Full-scan mode: found {len(target_files)} file(s) in {data_dir}")

    if not target_files:
        logger.warning("No files to process. Exiting.")
        return

    # --- Initialise embeddings & open/create Chroma ---
    logger.info("Initializing HuggingFace embeddings (local, no API key needed)...")
    embeddings = _get_embeddings()
    vectorstore = get_or_create_vectorstore(embeddings)
    before_count = vectorstore._collection.count()

    # --- Load, split, and upsert each file ---
    total_chunks = 0
    total_new = 0

    for file_path in target_files:
        logger.info(f"Loading: {file_path.name}")
        try:
            docs = _load_file(file_path)

            dept_set = {d.metadata.get("department") for d in docs}
            logger.info(f"  → {len(docs)} chunks | departments: {dept_set}")

            n_chunks, n_new = upsert_documents(vectorstore, docs, file_path)
            n_updated = n_chunks - n_new
            logger.info(
                f"  → upserted {n_chunks} chunks "
                f"({n_new} new, {n_updated} updated/unchanged)"
            )
            total_chunks += n_chunks
            total_new += n_new

        except Exception as e:
            logger.error(f"  ✗ Failed to process {file_path.name}: {e}")

    # --- Summary ---
    after_count = vectorstore._collection.count()
    logger.info(
        f"\n✅ Ingestion complete!"
        f"\n   Files processed : {len(target_files)}"
        f"\n   Chunks upserted : {total_chunks} ({total_new} new)"
        f"\n   DB size before  : {before_count} vectors"
        f"\n   DB size after   : {after_count} vectors"
        f"\n   Collection      : '{COLLECTION_NAME}' @ {CHROMA_DIR}"
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="HR Policy RAG — document ingestion pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python ingest.py                              # ingest all files in /data
  python ingest.py --file data/new_policy.md   # add/update a single file
  python ingest.py --reset                      # wipe DB and rebuild from scratch
  python ingest.py --file doc.md --reset        # wipe DB then ingest one file
""",
    )
    parser.add_argument(
        "--file",
        metavar="PATH",
        type=Path,
        action="append",  # allow --file a.md --file b.md
        default=None,
        help=(
            "Path to a single file to ingest. Can be specified multiple times. "
            "If omitted, all supported files in /data are ingested."
        ),
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        default=False,
        help="Delete the existing Chroma DB before ingesting (full rebuild).",
    )
    args = parser.parse_args()

    ingest(files=args.file, reset=args.reset)
