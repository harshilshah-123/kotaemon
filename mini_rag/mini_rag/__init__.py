"""
mini_rag package - tiny re-implementation inspired by kotaemon.

kotaemon architecture (simplified):
  BaseComponent (all components inherit run() / flow())
    ├─ Document (data carrier: text + metadata + embedding + id)
    ├─ Loaders: BaseReader -> PDFReader, etc. (file -> List[Document])
    ├─ Splitters: TokenSplitter (Document -> smaller Documents)
    ├─ Embeddings: BaseEmbeddings -> OpenAI, FastEmbed, etc. (text -> vector)
    ├─ Storages:
    │    ├─ DocStore (InMemory, SimpleFile) stores full Documents
    │    └─ VectorStore (InMemory, Qdrant, Chroma) stores embeddings + ids
    ├─ Indices:
    │    ├─ VectorIndexing: embed + add to VectorStore+DocStore
    │    └─ VectorRetrieval: embed query + vector search + (optional) hybrid + rerank
    └─ QA: AnswerWithContextPipeline (build prompt with retrieved docs + call LLM)

Our mini version keeps same flow but with 1 file per concept and local-only tools:
"""

from .document import Document, RetrievedDocument
from .loader import PDFLoader
from .splitter import SimpleSplitter
from .embeddings import OllamaEmbeddings, BaseEmbeddings
from .vectorstore import SimpleVectorStore, InMemoryDocStore
from .llm import OllamaLLM

__all__ = [
    "Document",
    "RetrievedDocument",
    "PDFLoader",
    "SimpleSplitter",
    "OllamaEmbeddings",
    "BaseEmbeddings",
    "SimpleVectorStore",
    "InMemoryDocStore",
    "OllamaLLM",
]
