"""
document.py - Data structure inspired by kotaemon's Document.

In kotaemon (libs/kotaemon/kotaemon/base/schema.py):
  - Document inherits from llama_index Document
  - Has content, text, metadata, embedding, doc_id, etc.
  - Specialized subclasses: DocumentWithEmbedding, RetrievedDocument

In our minimal version:
  - Plain dataclass, no llama_index dependency
  - One base Document + one RetrievedDocument (adds score)
  - Enough to carry text through the whole pipeline
"""
from __future__ import annotations
import uuid
from dataclasses import dataclass, field
from typing import Optional, Any


@dataclass
class Document:
    """
    Core data carrier. Every step in RAG passes Documents around.

    - text: the actual content (page text, chunk text, question, answer)
    - metadata: dict with file_name, page_label, chunk_id, etc.
    - doc_id: unique id used to link docstore and vectorstore
    - embedding: set after embedding step
    """

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    doc_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    embedding: Optional[list[float]] = None
    # extra raw content if needed (kotaemon uses content)
    content: Optional[Any] = None

    def __post_init__(self):
        if self.content is None:
            self.content = self.text

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "text": self.text,
            "metadata": self.metadata,
            "embedding": self.embedding,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Document":
        return cls(
            doc_id=data.get("doc_id", str(uuid.uuid4())),
            text=data.get("text", ""),
            metadata=data.get("metadata", {}),
            embedding=data.get("embedding"),
        )

    def __str__(self):
        return self.text[:200] + "..." if len(self.text) > 200 else self.text


@dataclass
class RetrievedDocument(Document):
    """
    Returned by retrieval. Same as Document but with similarity score.

    kotaemon has score + retrieval_metadata. We keep just score.
    """

    score: float = 0.0
    retrieval_metadata: dict = field(default_factory=dict)
