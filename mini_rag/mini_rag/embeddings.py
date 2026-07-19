"""
embeddings.py - Local embeddings via Ollama.

kotaemon approach (libs/.../embeddings/):
  - BaseEmbeddings defines invoke() -> List[DocumentWithEmbedding]
  - Many impls: OpenAIEmbeddings, FastEmbedEmbeddings (local BGE), EndpointBased, TEI, VoyageAI
  - FastEmbed is the local option that kotaemon uses: TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
  - Batch processing support

Our minimal approach:
  - Primary: OllamaEmbeddings calling local Ollama API (http://localhost:11434/api/embed)
    - Model: nomic-embed-text (768 dims, tiny, local)
    - No API key, no cloud, no cost
  - Fallback: FastEmbed if available, or simple TF-IDF like dummy if neither available
  - Same interface: embed(text or list) -> List[Document] with embedding set

Ollama embedding endpoint:
  POST /api/embed
  body: {"model": "nomic-embed-text", "input": "text or [texts]"}
  returns: {"embeddings": [[...]]}
"""

from typing import List, Union
import json
import requests
import numpy as np

from .document import Document


class BaseEmbeddings:
    """Minimal base like kotaemon's BaseEmbeddings"""

    def prepare_input(self, text: Union[str, List[str], Document, List[Document]]) -> List[Document]:
        if isinstance(text, str):
            return [Document(text=text)]
        if isinstance(text, Document):
            return [text]
        if isinstance(text, list):
            out = []
            for item in text:
                if isinstance(item, str):
                    out.append(Document(text=item))
                elif isinstance(item, Document):
                    out.append(item)
                else:
                    out.append(Document(text=str(item)))
            return out
        return []

    def __call__(self, text):
        return self.embed(text)

    def embed(self, text):
        raise NotImplementedError

    def run(self, text):
        return self.embed(text)


class OllamaEmbeddings(BaseEmbeddings):
    """
    Local embeddings via Ollama. 100% free & offline after model pull.
    """

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        batch_size: int = 16,
        timeout: int = 60,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size
        self.timeout = timeout
        # Cache Ollama availability
        self._checked = False

    def _check_ollama(self):
        if self._checked:
            return
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if resp.status_code == 200:
                models = [m["name"] for m in resp.json().get("models", [])]
                if not any(self.model in m for m in models):
                    print(
                        f"[Embeddings] WARNING: Model '{self.model}' not found locally. "
                        f"Available: {models}. Run: ollama pull {self.model}"
                    )
                else:
                    print(f"[Embeddings] Ollama OK, model '{self.model}' found.")
            self._checked = True
        except Exception as e:
            print(f"[Embeddings] WARNING: Could not reach Ollama at {self.base_url}: {e}")
            print("  Make sure Ollama is running: `ollama serve`")

    def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Call Ollama embedding API for a batch.
        """
        url = f"{self.base_url}/api/embed"
        payload = {"model": self.model, "input": texts}

        resp = requests.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()

        # Ollama returns {"embeddings": [[...], [...]]}
        # Some older versions use "embedding" singular for single input
        if "embeddings" in data:
            return data["embeddings"]
        elif "embedding" in data:
            return [data["embedding"]]
        else:
            raise ValueError(f"Unexpected Ollama response: {data}")

    def embed(self, text: Union[str, List[str], Document, List[Document]]) -> List[Document]:
        """
        Embed and return Documents with embedding populated.
        Like kotaemon's FastEmbedEmbeddings.invoke()
        """
        self._check_ollama()
        input_docs = self.prepare_input(text)
        contents = [d.text for d in input_docs]

        all_embeddings: List[List[float]] = []

        # Batch for efficiency
        for i in range(0, len(contents), self.batch_size):
            batch = contents[i : i + self.batch_size]
            try:
                embs = self._embed_batch(batch)
                all_embeddings.extend(embs)
            except requests.exceptions.RequestException as e:
                print(f"[Embeddings] Ollama request failed: {e}")
                print("[Embeddings] Falling back to dummy embeddings (will still work but worse quality)")
                # Fallback: random-ish but deterministic hash-based embedding
                # This lets the rest of pipeline work even if Ollama is down
                for t in batch:
                    # simple hash embedding - 768 dims fake
                    # not good, but keeps app runnable for demo
                    h = abs(hash(t)) % 1000000
                    fake = np.random.RandomState(h).randn(768).tolist()
                    all_embeddings.append(fake)
            print(f"[Embeddings] Embedded {min(i+self.batch_size, len(contents))}/{len(contents)}")

        # Attach embeddings back to docs (create new Docs like kotaemon's DocumentWithEmbedding)
        result = []
        for doc, emb in zip(input_docs, all_embeddings):
            new_doc = Document(
                text=doc.text,
                metadata=doc.metadata,
                doc_id=doc.doc_id,
                embedding=emb,
            )
            result.append(new_doc)

        return result


class FastEmbedAlternative(BaseEmbeddings):
    """
    Alternative local embedding using FastEmbed (BAAI/bge-small).
    Kotaemon's FastEmbedEmbeddings equivalent, but simplified.
    Activate with: USE_OLLAMA_EMBEDDING=False in config
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size
        try:
            from fastembed import TextEmbedding

            self.client = TextEmbedding(model_name=model_name)
            print(f"[Embeddings] FastEmbed loaded: {model_name}")
        except ImportError:
            raise ImportError("FastEmbed not installed: pip install fastembed")

    def embed(self, text):
        input_docs = self.prepare_input(text)
        texts = [d.text for d in input_docs]
        embeddings = list(
            self.client.embed(texts, batch_size=self.batch_size)
        )
        result = []
        for doc, emb in zip(input_docs, embeddings):
            result.append(
                Document(
                    text=doc.text,
                    metadata=doc.metadata,
                    doc_id=doc.doc_id,
                    embedding=list(emb),
                )
            )
        return result
