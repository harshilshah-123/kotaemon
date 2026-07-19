"""
vectorstore.py - Simple in-memory vector store + docstore.

kotaemon approach (libs/.../storages/):
  - BaseVectorStore / BaseDocumentStore abstract classes
  - Implementations:
    - InMemoryVectorStore: numpy cosine search
    - SimpleFileVectorStore: persists to file
    - ChromaVectorStore, QdrantVectorStore, LanceDB etc: external DBs
    - InMemoryDocumentStore, ElasticsearchDocumentStore etc
  - Methods: add(embeddings, ids), query(embedding, top_k, doc_ids)

Our minimal approach:
  - One class for vectors: SimpleVectorStore - holds ids + embeddings numpy array
  - One class for docs: InMemoryDocStore - dict doc_id -> Document
  - Persist to disk via pickle/json + .npy file (simple file store like kotaemon's SimpleFileVectorStore)
  - Cosine similarity search (kotaemon does same for simple case)
  - No external DB needed
"""

from typing import List, Dict, Tuple, Optional
import json
import pickle
from pathlib import Path

import numpy as np

from .document import Document, RetrievedDocument


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between a (1, dim) and b (N, dim) -> (N,)"""
    # Normalize
    a_norm = a / (np.linalg.norm(a) + 1e-9)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return np.dot(b_norm, a_norm)


class InMemoryDocStore:
    """
    Stores full Documents by id. Like kotaemon's InMemoryDocumentStore.
    """

    def __init__(self):
        self.docs: Dict[str, Document] = {}

    def add(self, docs: List[Document]):
        for doc in docs:
            self.docs[doc.doc_id] = doc
        print(f"[DocStore] Added {len(docs)} docs, total {len(self.docs)}")

    def get(self, ids: List[str]) -> List[Document]:
        return [self.docs[i] for i in ids if i in self.docs]

    def get_all(self) -> List[Document]:
        return list(self.docs.values())

    def query(self, text: str, top_k: int = 5, doc_ids: Optional[List[str]] = None) -> List[Document]:
        """
        Simple keyword full-text search for hybrid retrieval (like kotaemon's hybrid mode)
        """
        candidates = [self.docs[i] for i in doc_ids if i in self.docs] if doc_ids else list(self.docs.values())
        # Score by term overlap (very naive)
        q_terms = set(text.lower().split())
        scored = []
        for doc in candidates:
            d_terms = set(doc.text.lower().split())
            overlap = len(q_terms & d_terms)
            if overlap > 0:
                scored.append((overlap, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored[:top_k]]

    def save(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Save without embeddings to keep file small (or with, up to you)
        data = {doc_id: doc.to_dict() for doc_id, doc in self.docs.items()}
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"[DocStore] Saved to {path}")

    def load(self, path: Path):
        path = Path(path)
        if not path.exists():
            return
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.docs = {doc_id: Document.from_dict(d) for doc_id, d in data.items()}
        print(f"[DocStore] Loaded {len(self.docs)} docs from {path}")


class SimpleVectorStore:
    """
    In-memory cosine similarity search. Like kotaemon's InMemoryVectorStore + SimpleFileVectorStore.
    """

    def __init__(self):
        self.ids: List[str] = []
        self.embeddings: Optional[np.ndarray] = None  # shape (N, dim)
        self.dim: Optional[int] = None

    def add(self, embeddings: List[List[float]], ids: List[str]):
        """
        Add embeddings. Matches kotaemon's vector_store.add(embeddings=..., ids=...)
        """
        if not embeddings:
            return

        emb_arr = np.array(embeddings, dtype=np.float32)
        if self.embeddings is None:
            self.embeddings = emb_arr
            self.dim = emb_arr.shape[1]
        else:
            # Check dim matches
            if emb_arr.shape[1] != self.dim:
                raise ValueError(f"Embedding dim mismatch: expected {self.dim}, got {emb_arr.shape[1]}")
            self.embeddings = np.vstack([self.embeddings, emb_arr])

        self.ids.extend(ids)
        print(f"[VectorStore] Added {len(ids)} vectors, total {len(self.ids)}, dim={self.dim}")

    def add_documents(self, docs: List[Document]):
        """Convenience: extract embeddings from Documents"""
        embs = [d.embedding for d in docs if d.embedding is not None]
        ids = [d.doc_id for d in docs if d.embedding is not None]
        if len(embs) != len(docs):
            print(f"[VectorStore] Warning: {len(docs)-len(embs)} docs had no embedding, skipping")
        self.add(embs, ids)

    def query(self, embedding: List[float], top_k: int = 5, doc_ids: Optional[List[str]] = None, **kwargs) -> Tuple[List[float], List[float], List[str]]:
        """
        Query by embedding. Returns (embeddings, scores, ids) tuple like kotaemon.

        If doc_ids provided, filter to only those ids (scope filtering like kotaemon).
        """
        if self.embeddings is None or len(self.ids) == 0:
            return [], [], []

        q_emb = np.array(embedding, dtype=np.float32)

        # If filtering by scope
        if doc_ids is not None:
            # Find indices of allowed ids
            id_to_idx = {id_: idx for idx, id_ in enumerate(self.ids)}
            allowed_indices = [id_to_idx[i] for i in doc_ids if i in id_to_idx]
            if not allowed_indices:
                return [], [], []
            search_embs = self.embeddings[allowed_indices]
            search_ids = [self.ids[i] for i in allowed_indices]
        else:
            search_embs = self.embeddings
            search_ids = self.ids

        # Cosine similarity
        scores = cosine_similarity(q_emb, search_embs)

        # Top k
        top_k = min(top_k, len(scores))
        top_indices = np.argsort(scores)[::-1][:top_k]

        result_ids = [search_ids[i] for i in top_indices]
        result_scores = [float(scores[i]) for i in top_indices]
        result_embs = [search_embs[i].tolist() for i in top_indices]

        return result_embs, result_scores, result_ids

    def save(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Save embeddings as .npy + ids as json for simplicity
        if self.embeddings is not None:
            np.save(str(path.with_suffix(".npy")), self.embeddings)
        with open(path.with_suffix(".json"), "w") as f:
            json.dump({"ids": self.ids, "dim": self.dim}, f)
        print(f"[VectorStore] Saved to {path} (.npy + .json)")

    def load(self, path: Path):
        json_path = Path(path).with_suffix(".json")
        npy_path = Path(path).with_suffix(".npy")
        if not json_path.exists():
            return
        with open(json_path, "r") as f:
            data = json.load(f)
        self.ids = data["ids"]
        self.dim = data.get("dim")
        if npy_path.exists():
            self.embeddings = np.load(str(npy_path))
            self.dim = self.embeddings.shape[1]
        print(f"[VectorStore] Loaded {len(self.ids)} vectors from {path}")

    def __len__(self):
        return len(self.ids)
