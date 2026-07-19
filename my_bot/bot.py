#!/usr/bin/env python3
"""
my_bot/bot.py - Single-file Local RAG Bot (100% local, Ollama)

Just run:  python my_bot/bot.py
It will ingest PDFs from my_bot/data/, build local index, and start chatting.

What this is:
  A minimal, standalone version inspired by kotaemon's architecture,
  but in ONE file so you can understand every line.

How kotaemon structures RAG (from libs/kotaemon/kotaemon/):
  ---------------------------------------------------------
  1. Document (base/schema.py): data carrier - text + metadata + embedding + id
     - We: @dataclass Document (text, metadata, doc_id, embedding, score)

  2. Loaders (loaders/base.py + indices/ingests/files.py):
     KH_DEFAULT_FILE_EXTRACTORS maps .pdf -> PDFReader, .docx -> UnstructuredReader
     DocumentIngestor picks reader by extension and returns List[Document]
     - We: load_pdfs() using pypdf.PdfReader, one page = one Document

  3. Splitters (indices/splitters/__init__.py):
     TokenSplitter wraps llama_index TokenTextSplitter (chunk_size=1024, overlap=256)
     - We: split_text() sliding window 800 chars / 150 overlap, tries to break at \n or ". "

  4. Embeddings (embeddings/fastembed.py):
     FastEmbedEmbeddings uses local BGE model BAAI/bge-small-en-v1.5
     BaseEmbeddings.invoke() -> List[DocumentWithEmbedding]
     - We: embed_ollama() calls local Ollama POST /api/embed with nomic-embed-text
            100% local, no API key. Falls back to dummy deterministic embeddings if Ollama down.

  5. Storages (storages/vectorstores/ + docstores/):
     InMemoryVectorStore stores numpy array, query() does cosine similarity
     Returns (embeddings, scores, ids) like kotaemon
     - We: class VectorStore - same methods, saves to storage/embeddings.npy + docs.json

  6. QA (indices/qa/citation_qa.py):
     AnswerWithContextPipeline builds prompt with DEFAULT_QA_TEXT_PROMPT
     "{context}\nQuestion: {question}\nAnswer:" and calls llm.stream(messages)
     - We: ask_ollama() / ask_ollama_stream() builds same prompt, calls POST /api/chat with phi4-mini

  7. Full Pipeline (indices/vectorindex.py TextVectorQA):
     retrieval + qa combined
     - We: main loop does retrieval -> QA in one flow

Setup (one time):
  1. Install Ollama from https://ollama.com
  2. ollama pull phi4-mini        (or llama3.1:8b - ~2-4GB)
     ollama pull nomic-embed-text (embedding model - ~274MB)
  3. pip install pypdf requests numpy

Usage:
  python my_bot/bot.py --ingest                # rebuild index from my_bot/data/
  python my_bot/bot.py --ask "What is this?"   # single question
  python my_bot/bot.py                         # interactive chat (default)
"""

import os
import json
import uuid
import argparse
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict

# --- Dependency checks with friendly messages ---
try:
    import numpy as np
except ImportError:
    raise SystemExit("Missing numpy. Run: pip install numpy")

try:
    import requests
except ImportError:
    raise SystemExit("Missing requests. Run: pip install requests")

try:
    from pypdf import PdfReader
except ImportError:
    raise SystemExit("Missing pypdf. Run: pip install pypdf")

# Optional: for progress, not required
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, desc=""): return x

# ================== CONFIG (all local) ==================
# Same place as kotaemon's flowsettings.py but much simpler
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.environ.get("LLM_MODEL", "phi4-mini")          # alternatives: llama3.1:8b, gemma2:2b, qwen2.5:3b
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")  # local embedding model, no cloud
CHUNK_SIZE = 800       # chars per chunk (kotaemon uses 1024 tokens)
CHUNK_OVERLAP = 150    # overlap to keep context (kotaemon uses 256)
TOP_K = 4              # how many chunks to retrieve

# Paths relative to this file, so you can run from anywhere
BOT_DIR = Path(__file__).parent
DATA_DIR = BOT_DIR / "data"
STORAGE_DIR = BOT_DIR / "storage"
DATA_DIR.mkdir(exist_ok=True)
STORAGE_DIR.mkdir(exist_ok=True)

# ================== 1. DOCUMENT (kotaemon base/schema.py simplified) ==================
@dataclass
class Document:
    """
    Core data carrier - like kotaemon's Document.
    Every step passes Documents: loader -> splitter -> embedding -> store -> retrieval -> QA
    """
    text: str
    metadata: Dict = field(default_factory=dict)
    doc_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    embedding: List[float] = None
    score: float = 0.0  # only for retrieved docs

# ================== 2. LOADER (kotaemon loaders/base.py simplified) ==================
def load_pdfs(folder: Path) -> List[Document]:
    """Load all PDFs in folder, one Document per page. Like kotaemon's PDFReader + DocumentIngestor."""
    docs = []
    pdfs = list(folder.glob("*.pdf"))
    if not pdfs:
        print(f"[Loader] No PDFs in {folder}. Put PDFs there or we will create a demo.")
        return []

    for pdf_file in pdfs:
        try:
            reader = PdfReader(str(pdf_file))
            for i, page in enumerate(reader.pages):
                txt = page.extract_text() or ""
                if not txt.strip():
                    continue
                docs.append(Document(
                    text=txt,
                    metadata={"file_name": pdf_file.name, "file_path": str(pdf_file), "page": i+1}
                ))
            print(f"[Loader] {pdf_file.name}: {len(reader.pages)} pages")
        except Exception as e:
            print(f"[Loader] Failed {pdf_file.name}: {e}")

    print(f"[Loader] Total: {len(pdfs)} files -> {len(docs)} page-docs")
    return docs

def create_demo_pdf_if_needed():
    """If no PDFs, create a tiny demo PDF using reportlab if available, else dummy docs will be used."""
    if list(DATA_DIR.glob("*.pdf")):
        return
    print("[Setup] No PDFs found, creating demo PDF...")
    try:
        from reportlab.pdfgen import canvas
        c = canvas.Canvas(str(DATA_DIR / "demo.pdf"))
        c.setFont("Helvetica", 12)
        c.drawString(80, 750, "Demo Document for Local RAG Bot")
        c.drawString(80, 730, "The Eiffel Tower is in Paris, France. Built in 1889 by Gustave Eiffel.")
        c.drawString(80, 710, "It was built for the 1889 World's Fair.")
        c.drawString(80, 690, "Python was created by Guido van Rossum in 1991.")
        c.drawString(80, 670, "Kotaemon is an open-source RAG UI that does document Q&A with LLMs.")
        c.drawString(80, 650, "This bot mimics kotaemon: loader -> splitter -> embeddings -> vectorstore -> retrieval -> QA")
        c.drawString(80, 630, "All local via Ollama: phi4-mini for Q&A, nomic-embed-text for embeddings.")
        c.showPage()
        c.save()
        print(f"[Setup] Created {DATA_DIR / 'demo.pdf'}")
    except ImportError:
        print("[Setup] reportlab not installed, will use in-memory dummy docs (pip install reportlab to auto-create PDF)")

# ================== 3. SPLITTER (kotaemon splitters/TokenSplitter simplified) ==================
def split_text(text: str, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> List[str]:
    """Split long text into overlapping chunks. Like kotaemon's TokenSplitter but char-based."""
    if len(text) <= size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        if end < len(text):
            # Try to break at natural boundary in last 20%
            for sep in ["\n\n", "\n", ". ", " "]:
                pos = text.rfind(sep, start + size//2, end)
                if pos != -1:
                    end = pos + len(sep)
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap
    return chunks

def split_docs(docs: List[Document]) -> List[Document]:
    """Turn page-docs into smaller chunk-docs, preserving metadata. Like kotaemon's text_splitter(docs)."""
    out = []
    for doc in docs:
        for idx, ch in enumerate(split_text(doc.text)):
            out.append(Document(
                text=ch,
                metadata={**doc.metadata, "chunk_index": idx, "parent_id": doc.doc_id}
            ))
    print(f"[Splitter] {len(docs)} pages -> {len(out)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return out

# ================== 4. EMBEDDINGS (kotaemon embeddings/fastembed.py -> Ollama) ==================
def embed_ollama(texts: List[str], model=EMBED_MODEL) -> List[List[float]]:
    """
    Embed via local Ollama. Like kotaemon's FastEmbedEmbeddings.invoke() but uses /api/embed.
    100% local, no API key. Falls back to deterministic dummy vectors if Ollama not running.
    """
    url = f"{OLLAMA_URL}/api/embed"
    all_embs = []
    batch = 16
    for i in tqdm(range(0, len(texts), batch), desc="Embedding"):
        chunk = texts[i:i+batch]
        try:
            resp = requests.post(url, json={"model": model, "input": chunk}, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            all_embs.extend(data.get("embeddings", []))
        except Exception as e:
            # Fallback: deterministic fake embeddings so pipeline still works for demo
            if i == 0:
                print(f"[Embed] Ollama not reachable ({e}). Using dummy embeddings (install Ollama for real quality).")
                print(f"        Run: ollama pull {EMBED_MODEL} && ollama serve")
            for t in chunk:
                h = abs(hash(t)) % 1000000
                fake = np.random.RandomState(h).randn(768).tolist()
                all_embs.append(fake)
    return all_embs

# ================== 5. VECTORSTORE (kotaemon storages/in_memory.py + simple_file simplified) ==================
class VectorStore:
    """
    In-memory vector store + doc store combined.
    Like kotaemon's InMemoryVectorStore + InMemoryDocumentStore.
    Methods match kotaemon: add() and query() -> scores + ids
    """
    def __init__(self):
        self.docs: List[Document] = []
        self.embeddings = None  # numpy array (N, dim)

    def add(self, docs: List[Document]):
        embs = np.array([d.embedding for d in docs if d.embedding is not None], dtype=np.float32)
        valid_docs = [d for d in docs if d.embedding is not None]
        if len(valid_docs) == 0:
            print("[VectorStore] No embeddings to add")
            return
        if self.embeddings is None:
            self.embeddings = embs
        else:
            self.embeddings = np.vstack([self.embeddings, embs])
        self.docs.extend(valid_docs)
        print(f"[VectorStore] Added {len(valid_docs)}, total {len(self.docs)}, dim={self.embeddings.shape[1]}")

    def search(self, query_emb: List[float], top_k=TOP_K) -> List[Document]:
        """Cosine similarity search. Like kotaemon's vector_store.query()"""
        if self.embeddings is None or len(self.docs) == 0:
            return []
        q = np.array(query_emb, dtype=np.float32)
        q_norm = q / (np.linalg.norm(q) + 1e-9)
        db_norm = self.embeddings / (np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-9)
        scores = np.dot(db_norm, q_norm)  # cosine
        top_idx = np.argsort(scores)[::-1][:min(top_k, len(self.docs))]
        results = []
        for idx in top_idx:
            d = self.docs[idx]
            results.append(Document(text=d.text, metadata=d.metadata, doc_id=d.doc_id, embedding=d.embedding, score=float(scores[idx])))
        return results

    def save(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "embeddings.npy", self.embeddings)
        # Save docs without embeddings (smaller), embeddings already saved
        with open(folder / "docs.json", "w", encoding="utf-8") as f:
            json.dump([{"doc_id": d.doc_id, "text": d.text, "metadata": d.metadata} for d in self.docs], f, indent=2)
        print(f"[Store] Saved to {folder}")

    def load(self, folder: Path) -> bool:
        emb_path = folder / "embeddings.npy"
        docs_path = folder / "docs.json"
        if not emb_path.exists() or not docs_path.exists():
            return False
        self.embeddings = np.load(str(emb_path))
        with open(docs_path, encoding="utf-8") as f:
            data = json.load(f)
        self.docs = [Document(doc_id=d["doc_id"], text=d["text"], metadata=d["metadata"], embedding=self.embeddings[i].tolist()) for i, d in enumerate(data)]
        print(f"[Store] Loaded {len(self.docs)} chunks from {folder}")
        return True

# ================== 6. LLM (kotaemon llms/chats/ simplified -> Ollama) ==================
QA_PROMPT = """Use the following context to answer the question. If you don't know, say you don't know. Be concise.

Context:
{context}

Question: {question}

Answer:"""

def _ollama_chat(messages: List[Dict], model=LLM_MODEL, stream=False):
    """Raw Ollama /api/chat call."""
    url = f"{OLLAMA_URL}/api/chat"
    payload = {
        "model": model,
        "messages": messages,
        "stream": stream,
        "options": {"temperature": 0.2, "num_ctx": 4096}
    }
    if not stream:
        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json()["message"]["content"]
    else:
        # Streaming generator
        def gen():
            with requests.post(url, json=payload, stream=True, timeout=120) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    try:
                        j = json.loads(line.decode())
                        c = j.get("message", {}).get("content", "")
                        if c:
                            yield c
                        if j.get("done"):
                            break
                    except:
                        continue
        return gen()

def ask_ollama(question: str, context_docs: List[Document], model=LLM_MODEL) -> str:
    """Non-streaming QA, like kotaemon's AnswerWithContextPipeline.run()"""
    context = "\n\n".join([f"[{i+1}] {d.metadata.get('file_name','')} p.{d.metadata.get('page','')} (score {d.score:.2f}):\n{d.text}" for i, d in enumerate(context_docs)])
    if not context:
        context = "No relevant context found."
    prompt = QA_PROMPT.format(context=context, question=question)
    return _ollama_chat([{"role": "user", "content": prompt}], model=model, stream=False)

def ask_ollama_stream(question: str, context_docs: List[Document], model=LLM_MODEL):
    """Streaming QA, like kotaemon's stream()"""
    context = "\n\n".join([f"[{i+1}] {d.text}" for i, d in enumerate(context_docs)])
    prompt = QA_PROMPT.format(context=context or "No context", question=question)
    return _ollama_chat([{"role": "user", "content": prompt}], model=model, stream=True)

# ================== 7. BOT ORCHESTRATION (kotaemon TextVectorQA simplified) ==================
def ingest(data_dir: Path, storage_dir: Path) -> VectorStore:
    """Full ingest pipeline: load -> split -> embed -> store (like kotaemon VectorIndexing)"""
    create_demo_pdf_if_needed()
    page_docs = load_pdfs(data_dir)

    # If still no docs (no PDF and no reportlab), create in-memory dummy for demo
    if not page_docs:
        print("[Ingest] No PDFs, using dummy in-memory docs for demo")
        page_docs = [
            Document(text="The Eiffel Tower is in Paris, France. Built in 1889 by Gustave Eiffel for World's Fair.", metadata={"file_name": "demo.txt", "page": 1}),
            Document(text="Python was created by Guido van Rossum in 1991. It is widely used for AI.", metadata={"file_name": "demo.txt", "page": 2}),
            Document(text="Kotaemon is an open-source RAG UI. This bot mimics its pipeline: loader -> splitter -> embeddings -> vectorstore -> retrieval -> QA.", metadata={"file_name": "demo.txt", "page": 3}),
        ]

    chunk_docs = split_docs(page_docs)

    # Embed
    print(f"[Embed] Embedding {len(chunk_docs)} chunks with {EMBED_MODEL} at {OLLAMA_URL}")
    texts = [d.text for d in chunk_docs]
    embs = embed_ollama(texts, model=EMBED_MODEL)
    for d, e in zip(chunk_docs, embs):
        d.embedding = e

    # Store
    vs = VectorStore()
    vs.add(chunk_docs)
    vs.save(storage_dir)
    print(f"[Ingest] Done! {len(chunk_docs)} chunks saved to {storage_dir}")
    return vs

def load_or_ingest(data_dir: Path, storage_dir: Path) -> VectorStore:
    vs = VectorStore()
    if vs.load(storage_dir):
        return vs
    print("[Store] No existing index, running ingest...")
    return ingest(data_dir, storage_dir)

def main():
    parser = argparse.ArgumentParser(description="Single-file Local RAG Bot - kotaemon inspired, Ollama local")
    parser.add_argument("--ingest", action="store_true", help="Force re-ingest PDFs from data/")
    parser.add_argument("--ask", type=str, help="Ask single question and exit")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="Number of chunks to retrieve")
    args = parser.parse_args()

    print(f"""
=== Local RAG Bot (kotaemon-inspired) ===
LLM: {LLM_MODEL}  |  Embed: {EMBED_MODEL}  |  Ollama: {OLLAMA_URL}
Data: {DATA_DIR}  |  Storage: {STORAGE_DIR}
One file: {__file__} - you can read every step!
""")

    # Check Ollama quick
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        if r.status_code == 200:
            models = [m["name"] for m in r.json().get("models", [])]
            print(f"[Ollama] Running. Models available: {models[:5]}")
            if not any(LLM_MODEL in m for m in models):
                print(f"[Ollama] WARNING: {LLM_MODEL} not found. Run: ollama pull {LLM_MODEL}")
            if not any(EMBED_MODEL in m for m in models):
                print(f"[Ollama] WARNING: {EMBED_MODEL} not found. Run: ollama pull {EMBED_MODEL}")
        else:
            print("[Ollama] Not responding properly")
    except Exception as e:
        print(f"[Ollama] Not reachable at {OLLAMA_URL} ({e}). Will use dummy embeddings and need Ollama for LLM answers.")
        print(f"         Install Ollama from https://ollama.com and run: ollama serve, ollama pull {LLM_MODEL}, ollama pull {EMBED_MODEL}")

    # Load or ingest
    if args.ingest:
        vs = ingest(DATA_DIR, STORAGE_DIR)
    else:
        vs = load_or_ingest(DATA_DIR, STORAGE_DIR)

    if len(vs.docs) == 0:
        print("No index. Add PDFs to data/ and run --ingest")
        return

    # Single question mode
    if args.ask:
        q = args.ask
        q_emb = embed_ollama([q], model=EMBED_MODEL)[0]
        hits = vs.search(q_emb, top_k=args.top_k)
        print(f"\nQ: {q}\n\nRetrieved {len(hits)} chunks:")
        for i, h in enumerate(hits, 1):
            print(f"[{i}] {h.metadata.get('file_name')} p.{h.metadata.get('page')} score={h.score:.3f}\n{h.text[:200]}...\n")
        try:
            ans = ask_ollama(q, hits, model=LLM_MODEL)
            print(f"\nA: {ans}")
        except Exception as e:
            print(f"\n[LLM] Failed ({e}). Retrieval still works! Start Ollama for answers.")
            print(f"      Retrieval results shown above are the RAG part.")
        return

    # Interactive loop - the actual bot
    print(f"\n=== Bot Ready! {len(vs.docs)} chunks loaded. Type question, 'quit' to exit ===\n")
    print("Example: 'Where is Eiffel Tower?' or 'What is kotaemon?'\n")
    while True:
        try:
            q = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break
        if not q:
            continue
        if q.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break
        if q.lower() == "reingest":
            vs = ingest(DATA_DIR, STORAGE_DIR)
            continue

        # Retrieval (like kotaemon VectorRetrieval)
        q_emb = embed_ollama([q], model=EMBED_MODEL)[0]
        hits = vs.search(q_emb, top_k=args.top_k)

        # QA with streaming (like kotaemon AnswerWithContextPipeline.stream)
        print("Bot: ", end="", flush=True)
        full = ""
        try:
            for token in ask_ollama_stream(q, hits, model=LLM_MODEL):
                print(token, end="", flush=True)
                full += token
            print("\n")
        except Exception as e:
            print(f"\n[LLM Error: {e}]\nBut I retrieved {len(hits)} docs:")
            for i, h in enumerate(hits, 1):
                print(f"[{i}] {h.text[:300]}...")
            print("\nStart Ollama for real answers: ollama serve\n")
            continue

        # Show sources (like kotaemon citation)
        if hits:
            print(f"--- Sources (top {len(hits)}) ---")
            for i, h in enumerate(hits, 1):
                src = h.metadata.get("file_name", "?")
                page = h.metadata.get("page", "?")
                print(f"[{i}] {src} p.{page} score={h.score:.3f}")
            print()

if __name__ == "__main__":
    main()
