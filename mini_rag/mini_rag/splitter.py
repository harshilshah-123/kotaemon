"""
splitter.py - Text chunking.

kotaemon approach (libs/.../indices/splitters/__init__.py):
  - BaseSplitter inherits DocTransformer
  - TokenSplitter wraps llama_index TokenTextSplitter (chunk_size=1024, overlap=256)
  - Also SentenceWindowSplitter etc.
  - Input: List[Document], Output: List[Document] smaller chunks
  - Preserves metadata and gives each chunk new id

Our minimal approach:
  - Simple sliding window over characters (easier than tokens, no tiktoken needed)
  - Keeps metadata chain: file_name, page_label + chunk_index, chunk_id
  - Overlap ensures we don't cut sentences in middle badly
"""

from typing import List
from .document import Document


class SimpleSplitter:
    """
    Character-based splitter with overlap.
    Inspired by kotaemon's TokenSplitter but much simpler.
    """

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150, separator: str = "\n"):
        """
        chunk_size: max chars per chunk
        chunk_overlap: overlap between chunks to preserve context
        separator: try to split on this first (kotaemon uses "\n\n" then backups)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separator = separator

    def split_text(self, text: str) -> List[str]:
        """
        Core splitting logic.
        1. If text shorter than chunk_size, return as is.
        2. Else slide window with overlap, try to break at separator or space.
        """
        if len(text) <= self.chunk_size:
            return [text]

        chunks = []
        start = 0
        # Slide until end
        while start < len(text):
            end = start + self.chunk_size

            if end < len(text):
                # Try to avoid cutting in middle of word/sentence
                # Look backwards for separator within last 20% of chunk
                search_start = int(end - self.chunk_size * 0.2)
                # Prefer newline, then ". ", then space
                for sep in [self.separator, "\n", ". ", " "]:
                    pos = text.rfind(sep, search_start, end)
                    if pos != -1 and pos > start + self.chunk_size * 0.5:
                        end = pos + len(sep)
                        break

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            if end >= len(text):
                break

            # Move start with overlap
            start = end - self.chunk_overlap

        return chunks

    def __call__(self, documents: List[Document]) -> List[Document]:
        """
        Split list of Documents into smaller chunked Documents.
        Keeps original metadata + adds chunk_index.
        """
        chunked_docs: List[Document] = []

        for doc in documents:
            text_chunks = self.split_text(doc.text)
            for idx, chunk_text in enumerate(text_chunks):
                # Copy metadata
                new_meta = dict(doc.metadata)
                new_meta.update(
                    {
                        "chunk_index": idx,
                        "chunk_id": f"{doc.doc_id}_{idx}",
                        "orig_doc_id": doc.doc_id,
                    }
                )
                chunked_doc = Document(
                    text=chunk_text,
                    metadata=new_meta,
                )
                chunked_docs.append(chunked_doc)

        print(f"[Splitter] {len(documents)} docs -> {len(chunked_docs)} chunks (size={self.chunk_size}, overlap={self.chunk_overlap})")
        return chunked_docs

    def run(self, documents: List[Document]) -> List[Document]:
        return self.__call__(documents)
