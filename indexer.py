"""
Constitution Indexer
Parses the Constitution of Pakistan PDF and indexes it into ChromaDB
using sentence-transformers embeddings for semantic search.

Run once before using the app:
    python indexer.py
"""

import hashlib
import os
import re
import sys
from pathlib import Path

# ── sqlite3 patch for ChromaDB ────────────────────────────────────────────────
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ── Constants ─────────────────────────────────────────────────────────────────
_ROOT = Path(__file__).parent
PDF_PATH    = _ROOT / "data" / "constitution.pdf"
CHROMA_DIR  = str(_ROOT / "chroma_db")
COLLECTION  = "pakistan_constitution"
EMBED_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE  = 800
OVERLAP     = 100
BATCH_SIZE  = 100


# ── PDF extraction ────────────────────────────────────────────────────────────
def extract_pages(pdf_path: str) -> list[dict]:
    """Extract text from each page of the PDF."""
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages.append({"text": text, "page": i})
    return pages


# ── Article detection ─────────────────────────────────────────────────────────
def detect_article(text: str) -> str:
    """
    Try to identify the primary Article number at the start of a chunk.
    Returns e.g. '10A' or '' if not detected.
    """
    # Match: "10A.  Right to fair trial" at start of text
    m = re.match(r"^\s*(\d+[A-Z]?)\.\s+\w", text)
    if m:
        return m.group(1)
    # Match: "Article 10A" anywhere in first 100 chars
    m = re.search(r"\bArticle\s+(\d+[A-Z]?)\b", text[:100])
    if m:
        return m.group(1)
    return ""


# ── Text chunking ─────────────────────────────────────────────────────────────
def chunk_text(text: str) -> list[str]:
    """Split text into overlapping chunks, preferring natural boundaries."""
    if not text.strip():
        return []
    if len(text) <= CHUNK_SIZE:
        return [text.strip()]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))

        if end < len(text):
            # Prefer to split on a natural boundary
            for sep in ["\n\n", "\n", ". ", " "]:
                pos = text.rfind(sep, start + CHUNK_SIZE // 2, end)
                if pos > start:
                    end = pos + len(sep)
                    break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - OVERLAP

    return chunks


# ── Main indexing function ────────────────────────────────────────────────────
def index_constitution(
    pdf_path: str | None = None,
    progress_callback=None,
) -> tuple[int, str | None]:
    """
    Parse the Constitution PDF and index it into ChromaDB.

    Args:
        pdf_path:          Path to the PDF (defaults to data/constitution.pdf)
        progress_callback: Optional callable(str) for status updates

    Returns:
        (chunks_indexed, error_message)  — error_message is None on success
    """
    if pdf_path is None:
        pdf_path = str(PDF_PATH)

    def log(msg: str):
        if progress_callback:
            progress_callback(msg)
        else:
            print(msg)

    if not os.path.exists(pdf_path):
        return 0, f"PDF not found: {pdf_path}"

    try:
        # 1. Extract text
        log("Extracting text from PDF...")
        pages = extract_pages(pdf_path)
        log(f"   {len(pages)} pages with text found.")

        # 2. Chunk
        log("Chunking text...")
        all_chunks: list[dict] = []
        for page in pages:
            for idx, chunk in enumerate(chunk_text(page["text"])):
                all_chunks.append({
                    "text":        chunk,
                    "page":        page["page"],
                    "article":     detect_article(chunk),
                    "chunk_index": idx,
                })
        log(f"   {len(all_chunks)} chunks created.")

        if not all_chunks:
            return 0, "No text could be extracted from the PDF."

        # 3. Load model
        log(f"Loading embedding model ({EMBED_MODEL})...")
        model = SentenceTransformer(EMBED_MODEL)

        # 4. Embed
        log("Generating embeddings...")
        texts = [c["text"] for c in all_chunks]
        embeddings = model.encode(texts, batch_size=32, show_progress_bar=False)
        log(f"   {len(embeddings)} embeddings generated.")

        # 5. Store in ChromaDB
        log("Writing to ChromaDB...")
        client = chromadb.PersistentClient(path=CHROMA_DIR)

        # Reset existing collection
        try:
            client.delete_collection(COLLECTION)
        except chromadb.errors.NotFoundError:
            pass

        collection = client.get_or_create_collection(
            name=COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

        for i in range(0, len(all_chunks), BATCH_SIZE):
            batch       = all_chunks[i : i + BATCH_SIZE]
            batch_texts = texts[i : i + BATCH_SIZE]
            batch_embs  = embeddings[i : i + BATCH_SIZE]

            ids = [
                hashlib.md5(
                    f"p{c['page']}c{c['chunk_index']}:{c['text'][:40]}".encode()
                ).hexdigest()
                for c in batch
            ]
            metadatas = [
                {
                    "page":        c["page"],
                    "article":     c["article"],
                    "chunk_index": c["chunk_index"],
                }
                for c in batch
            ]
            collection.upsert(
                ids=ids,
                documents=batch_texts,
                embeddings=[e.tolist() for e in batch_embs],
                metadatas=metadatas,
            )

        log(f"Done! {len(all_chunks)} chunks indexed into ChromaDB.")
        return len(all_chunks), None

    except Exception as exc:
        return 0, str(exc)


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Constitution of Pakistan — Indexer")
    print("=" * 60)
    count, error = index_constitution()
    if error:
        print(f"\nERROR: {error}")
        sys.exit(1)
    print(f"\nSuccess — {count} chunks ready for semantic search.")
