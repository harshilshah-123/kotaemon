"""
simple_rag.py - Fully self-contained single-file RAG (250 lines)
Minimal local PDF Q&A using Ollama.

This is the "explain every part" version:
- You can read top-to-bottom and understand entire pipeline
- No external dependencies besides pypdf, requests, numpy
- Does same as modular version but in one file

Inspired by kotaemon structure:
  kotaemon: BaseComponent -> Document -> Loader -> Splitter -> Embeddings -> VectorStore -> Retrieval -> QA
  here:     dataclasses  -> Document -> PDFLoader -> chunk_text -> embed_ollama -> cosine_search -> prompt+ollama chat

Run:
  ollama pull phi4-mini
  ollama pull nomic-embed-text
  pip install pypdf requests numpy tqdm
  mkdir data && cp your.pdf data/
  python simple_rag.py --ingest
  python simple_rag.py --ask "What is this document about?"
"""

import json
import uuid
import argparse
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict

import numpy as np
import requests
from pypdf import PdfReader
from tqdm import tqdm

# --- Config (same as config.py but inline for single-file clarity) ---
OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "phi4-mini"          # or llama3.1:8b
EMBED_MODEL = "nomic-embed-text"  # local embedding model
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4


# --- 1. Document (kotaemon's Document simplified) ---
@dataclass
class Document:
    text: str
    metadata: Dict = field(default_factory=dict)
    doc_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    embedding: List[float] = None
    score: float = 0.0  # for retrieved docs


# --- 2. PDF Loader (kotaemon's BaseReader -> PDFReader simplified) ---
def load_pdfs(folder: Path) -> List[Document]:
    """Load PDFs, one Document per page like kotaemon does initially."""
    docs = []
    for pdf_file in folder.glob("*.pdf"):
        reader = PdfReader(str(pdf_file))
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if not text.strip():
                continue
            docs.append(
                Document(
                    text=text,
                    metadata={"file_name": pdf_file.name, "page": i + 1},
                )
            )
        print(f"Loaded {pdf_file.name}: {len(reader.pages)} pages")
    print(f"Total page-docs: {len(docs)}")
    return docs


# --- 3. Splitter (kotaemon's TokenSplitter simplified) ---
def chunk_text(text: str, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> List[str]:
    """Sliding window chunker with overlap."""
    if len(text) <= size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        # Try to break at sentence end near end of chunk
        if end < len(text):
            for sep in ["\n\n", "\n", ". ", " "]:
                pos = text.rfind(sep, start + size // 2, end)
                if pos != -1:
                    end = pos + len(sep)
                    break
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def split_docs(docs: List[Document]) -> List[Document]:
    """Split page-docs into smaller chunk-docs."""
    chunked = []
    for doc in docs:
        for idx, c in enumerate(chunk_text(doc.text)):
            chunked.append(
                Document(
                    text=c,
                    metadata={
                        **doc.metadata,
                        "chunk_index": idx,
                        "parent_id": doc.doc_id,
                    },
                )
            )
    print(f"Split into {len(chunked)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunked


# --- 4. Embeddings (kotaemon's FastEmbedEmbeddings -> OllamaEmbeddings) ---
def embed_ollama(texts: List[str], model=EMBED_MODEL) -> List[List[float]]:
    """Call Ollama embedding API - 100% local, no API key. Fallback to dummy if Ollama down."""
    url = f"{OLLAMA_URL}/api/embed"
    all_embs = []
    batch_size = 16
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
        batch = texts[i : i + batch_size]
        try:
            resp = requests.post(url, json={"model": model, "input": batch}, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            all_embs.extend(data["embeddings"])
        except Exception as e:
            print(f"[Embed] Ollama failed ({e}), using dummy deterministic embeddings so pipeline still works")
            for t in batch:
                # deterministic fake embedding based on hash - lets demo run without Ollama
                h = abs(hash(t)) % 1000000
                fake = np.random.RandomState(h).randn(768).tolist()
                all_embs.append(fake)
    return all_embs


# --- 5. Vector Store (kotaemon's InMemoryVectorStore + SimpleFile) ---
class VectorStore:
    """Tiny in-memory cosine similarity store."""

    def __init__(self):
        self.docs: List[Document] = []
        self.embeddings: np.ndarray = None

    def add(self, docs: List[Document]):
        embs = np.array([d.embedding for d in docs], dtype=np.float32)
        if self.embeddings is None:
            self.embeddings = embs
        else:
            self.embeddings = np.vstack([self.embeddings, embs])
        self.docs.extend(docs)
        print(f"VectorStore: {len(self.docs)} docs, dim={self.embeddings.shape[1]}")

    def search(self, query_emb: List[float], top_k=TOP_K) -> List[Document]:
        q = np.array(query_emb, dtype=np.float32)
        # cosine similarity
        q_norm = q / (np.linalg.norm(q) + 1e-9)
        db_norm = self.embeddings / (np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-9)
        scores = np.dot(db_norm, q_norm)
        top_idx = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_idx:
            doc = self.docs[idx]
            # Return copy with score
            results.append(
                Document(
                    text=doc.text,
                    metadata=doc.metadata,
                    doc_id=doc.doc_id,
                    embedding=doc.embedding,
                    score=float(scores[idx]),
                )
            )
        return results

    def save(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "embeddings.npy", self.embeddings)
        # Save docs without embeddings to keep json light, plus store embeddings separately if needed
        serial = [
            {"doc_id": d.doc_id, "text": d.text, "metadata": d.metadata}
            for d in self.docs
        ]
        with open(path / "docs.json", "w") as f:
            json.dump(serial, f, indent=2)
        print(f"Saved index to {path}")

    def load(self, path: Path):
        emb_path = path / "embeddings.npy"
        docs_path = path / "docs.json"
        if not emb_path.exists():
            print(f"No index at {path}, run --ingest first")
            return
        self.embeddings = np.load(emb_path)
        with open(docs_path) as f:
            serial = json.load(f)
        self.docs = [
            Document(
                doc_id=d["doc_id"],
                text=d["text"],
                metadata=d["metadata"],
                embedding=self.embeddings[i].tolist(),
            )
            for i, d in enumerate(serial)
        ]
        print(f"Loaded index: {len(self.docs)} docs from {path}")


# --- 6. LLM (kotaemon's ChatLLM -> OllamaLLM) ---
def ask_ollama(question: str, context_docs: List[Document], model=LLM_MODEL) -> str:
    """Build prompt with context like kotaemon's AnswerWithContextPipeline and call Ollama."""
    # Format context like kotaemon's format_context
    context = "\n\n".join(
        [
            f"[{i+1}] From {d.metadata.get('file_name')} page {d.metadata.get('page')} (score {d.score:.2f}):\n{d.text}"
            for i, d in enumerate(context_docs)
        ]
    )

    prompt = f"""Use the following context to answer the question.
If you don't know, say you don't know. Be concise and explain.

Context:
{context}

Question: {question}

Answer:"""

    # Call Ollama chat API
    url = f"{OLLAMA_URL}/api/chat"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0.2, "num_ctx": 4096},
    }
    print(f"Calling Ollama LLM ({model})...")
    resp = requests.post(url, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def ask_ollama_stream(question: str, context_docs: List[Document], model=LLM_MODEL):
    """Streaming version."""
    context = "\n\n".join(
        [f"[{i+1}] {d.text}" for i, d in enumerate(context_docs)]
    )
    prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    url = f"{OLLAMA_URL}/api/chat"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "options": {"temperature": 0.2},
    }
    with requests.post(url, json=payload, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            chunk = json.loads(line.decode())
            content = chunk.get("message", {}).get("content", "")
            if content:
                yield content
            if chunk.get("done"):
                break


# --- 7. Main orchestration (like kotaemon's app flow) ---
def main():
    parser = argparse.ArgumentParser(description="Simple local RAG - kotaemon inspired")
    parser.add_argument("--ingest", action="store_true", help="Ingest PDFs from ./data")
    parser.add_argument("--ask", type=str, help="Ask one question")
    parser.add_argument("--data", default="./data")
    parser.add_argument("--storage", default="./storage")
    args = parser.parse_args()

    data_dir = Path(args.data)
    storage_dir = Path(args.storage)
    vs = VectorStore()

    if args.ingest:
        data_dir.mkdir(exist_ok=True)
        page_docs = load_pdfs(data_dir)
        chunks = split_docs(page_docs)
        if not chunks:
            print("No chunks, add PDFs to ./data")
            return
        # Embed
        texts = [c.text for c in chunks]
        embs = embed_ollama(texts)
        for doc, emb in zip(chunks, embs):
            doc.embedding = emb
        vs.add(chunks)
        vs.save(storage_dir)
        print("Ingest done!")
        return

    # For QA, load index
    vs.load(storage_dir)
    if len(vs.docs) == 0:
        print("No index, run --ingest first")
        return

    if args.ask:
        # Embed query same as docs (kotaemon does same)
        q_emb = embed_ollama([args.ask])[0]
        hits = vs.search(q_emb, top_k=TOP_K)
        answer = ask_ollama(args.ask, hits)
        print(f"\nQ: {args.ask}\n\nA: {answer}\n")
        print("Sources:")
        for i, h in enumerate(hits, 1):
            print(f"[{i}] {h.metadata} score={h.score:.3f} text={h.text[:100]}...")
        return

    # Interactive loop
    print(f"\nLocal RAG ready! LLM={LLM_MODEL}, Embed={EMBED_MODEL}, {len(vs.docs)} chunks")
    print("Type question, 'quit' to exit\n")
    while True:
        try:
            q = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if q.lower() in ("quit", "exit"):
            break
        if not q:
            continue
        q_emb = embed_ollama([q])[0]
        hits = vs.search(q_emb)
        print("Assistant: ", end="", flush=True)
        for token in ask_ollama_stream(q, hits):
            print(token, end="", flush=True)
        print("\n")
        print(f"(sources: {', '.join([h.metadata.get('file_name','?')+' p.'+str(h.metadata.get('page','?')) for h in hits])})\n")


if __name__ == "__main__":
    main()
