#!/usr/bin/env python3
"""A deliberately small, fully local PDF RAG chatbot.

Put PDFs in data/, make sure Ollama and its models are installed locally, then run:
    python bot.py --rebuild
"""

# ============================ 1. SETTINGS ================================
# Keeping settings at the top makes this demo easy to tune. Both models are
# served by Ollama on this computer; the program never calls a cloud service.
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import ollama
from pypdf import PdfReader

DATA_DIR = Path(__file__).parent / "data"
DATABASE_PATH = DATA_DIR / "ragbot.sqlite3"
EMBED_MODEL = "nomic-embed-text"  # Small model designed for semantic search.
CHAT_MODEL = "phi4-mini"          # Change to any locally pulled chat model.
CHUNK_SIZE = 180                   # Words per searchable passage.
CHUNK_OVERLAP = 35                 # Repeated words help preserve context.
RESULT_COUNT = 4                   # Pass this many useful passages to the LLM.


# ===================== 2. PDF INGESTION AND CHUNKING ======================
# PDFs are read page by page so the source name and page number can later be
# shown with an answer. Long page text is split into overlapping word chunks:
# embeddings work better on focused passages than on an entire document.
def read_pdfs_and_make_chunks() -> list[dict]:
    """Return one dictionary per non-empty PDF text chunk in data/."""
    pdf_files = sorted(DATA_DIR.glob("*.pdf"))
    if not pdf_files:
        raise RuntimeError(f"No PDF files found. Put PDFs in {DATA_DIR} first.")

    chunks: list[dict] = []
    for pdf_path in pdf_files:
        try:
            reader = PdfReader(pdf_path)
            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                for chunk_number, text_chunk in enumerate(split_into_chunks(text), 1):
                    chunks.append(
                        {
                            "text": text_chunk,
                            "source": pdf_path.name,
                            "page": page_number,
                            "chunk": chunk_number,
                        }
                    )
        except Exception as error:
            print(f"Skipping {pdf_path.name}: could not read it ({error})")

    if not chunks:
        raise RuntimeError("No extractable text was found in the PDFs.")
    return chunks


def split_into_chunks(text: str) -> list[str]:
    """Split text into overlapping word groups, dropping blank pages."""
    words = text.split()
    if not words:
        return []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    return [" ".join(words[start : start + CHUNK_SIZE]) for start in range(0, len(words), step)]


# ================= 3. LOCAL EMBEDDINGS AND VECTOR STORAGE =================
# An embedding is a list of numbers that represents a passage's meaning.
# Ollama creates these numbers locally. SQLite stores each text chunk, its
# source details, and its embedding together in data/ragbot.sqlite3 so the
# next run can search without embedding the PDFs again.
def local_embedding(client: ollama.Client, text: str) -> np.ndarray:
    """Ask local Ollama for one embedding and convert it to a NumPy vector."""
    response = client.embed(model=EMBED_MODEL, input=text)
    return np.asarray(response["embeddings"][0], dtype=np.float32)


def rebuild_index(client: ollama.Client) -> None:
    """Read all PDFs, replace the old SQLite index, and embed every chunk."""
    chunks = read_pdfs_and_make_chunks()
    connection = sqlite3.connect(DATABASE_PATH)
    try:
        connection.execute("DROP TABLE IF EXISTS chunks")
        connection.execute(
            """CREATE TABLE chunks (
                text TEXT NOT NULL, source TEXT NOT NULL, page INTEGER NOT NULL,
                chunk_number INTEGER NOT NULL, embedding BLOB NOT NULL
            )"""
        )
        print(f"Embedding {len(chunks)} chunks with local model '{EMBED_MODEL}'...")
        for number, item in enumerate(chunks, start=1):
            vector = local_embedding(client, item["text"])
            connection.execute(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
                (item["text"], item["source"], item["page"], item["chunk"], vector.tobytes()),
            )
            if number % 10 == 0 or number == len(chunks):
                print(f"  {number}/{len(chunks)} chunks indexed")
        connection.commit()
    finally:
        connection.close()


# ======================= 4. RETRIEVAL (VECTOR SEARCH) =====================
# To answer a question, embed the question with the same local model. Compare
# its vector with every stored vector using cosine similarity: closer vectors
# are more likely to discuss the same idea. This simple scan is intentionally
# easy to read; it is appropriate for a small demo collection.
def retrieve(client: ollama.Client, question: str) -> list[dict]:
    """Return the RESULT_COUNT chunks most semantically similar to question."""
    question_vector = local_embedding(client, question)
    question_length = np.linalg.norm(question_vector)
    if question_length == 0:
        return []

    connection = sqlite3.connect(DATABASE_PATH)
    try:
        rows = connection.execute("SELECT text, source, page, chunk_number, embedding FROM chunks").fetchall()
    finally:
        connection.close()

    matches = []
    for text, source, page, chunk_number, stored_bytes in rows:
        vector = np.frombuffer(stored_bytes, dtype=np.float32)
        denominator = question_length * np.linalg.norm(vector)
        score = float(np.dot(question_vector, vector) / denominator) if denominator else 0.0
        matches.append({"text": text, "source": source, "page": page, "chunk": chunk_number, "score": score})
    return sorted(matches, key=lambda match: match["score"], reverse=True)[:RESULT_COUNT]


# ====================== 5. ANSWER GENERATION WITH OLLAMA ==================
# The selected passages become context for a second, local Ollama call. The
# prompt tells the chat model not to invent facts when the PDFs do not answer
# the question, which makes this a retrieval-augmented (rather than purely
# memory-based) answer.
def answer_question(client: ollama.Client, question: str) -> tuple[str, list[dict]]:
    """Retrieve relevant passages, then ask the local chat model to answer."""
    matches = retrieve(client, question)
    context = "\n\n".join(
        f"[Source: {match['source']}, page {match['page']}]\n{match['text']}"
        for match in matches
    )
    prompt = f"""Answer the question using only the PDF context below.
If the context does not contain the answer, say that clearly. Do not make up facts.
Mention source filenames and page numbers when useful.

PDF context:
{context}

Question: {question}
"""
    response = client.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0},
    )
    return response["message"]["content"], matches


# ======================== 6. COMMAND-LINE CHAT LOOP =======================
# This is the small user interface: build an index when needed, then repeatedly
# accept questions. Type quit (or press Ctrl+C) to stop; the SQLite index stays
# in data/ for the next run.
def main() -> None:
    parser = argparse.ArgumentParser(description="A fully local PDF RAG chatbot")
    parser.add_argument("--rebuild", action="store_true", help="re-read PDFs and replace the saved index")
    args = parser.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    client = ollama.Client(host="http://localhost:11434")
    try:
        # This harmless call gives a friendly failure if Ollama is not running.
        client.list()
        if args.rebuild or not DATABASE_PATH.exists():
            rebuild_index(client)
    except Exception as error:
        print("Could not use local Ollama or build the index.")
        print(f"Details: {error}")
        print(f"Start Ollama, then run: ollama pull {EMBED_MODEL} && ollama pull {CHAT_MODEL}")
        sys.exit(1)

    print("\nReady. Ask about your PDFs. Type 'quit' to exit.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if question.lower() in {"quit", "exit"}:
            print("Goodbye.")
            break
        if not question:
            continue
        try:
            answer, matches = answer_question(client, question)
            print(f"\nBot: {answer}")
            print("\nRetrieved passages:")
            for match in matches:
                print(f"  - {match['source']}, page {match['page']} (similarity {match['score']:.3f})")
        except Exception as error:
            print(f"Could not answer that question: {error}")


if __name__ == "__main__":
    main()
