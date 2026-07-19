"""
pipelines.py - Ingestion, Indexing, Retrieval, QA.

This file mirrors kotaemon's 3 core concepts:

kotaemon:
  1. DocumentIngestor (indices/ingests/files.py)
     - Takes file paths
     - Picks reader via extension
     - Splits via text_splitter
     -> List[Document] chunks

  2. VectorIndexing (indices/vectorindex.py)
     - Takes List[Document]
     - Embeds via self.embedding()
     - Adds to vector_store + doc_store
     -> stored

  3. VectorRetrieval (indices/vectorindex.py)
     - Takes query str
     - Embeds query
     - vector_store.query() + doc_store.get()
     - Optional hybrid full-text search + rerankers
     -> List[RetrievedDocument]

  4. AnswerWithContextPipeline (indices/qa/citation_qa.py)
     - Takes question + evidence str
     - Builds prompt via PromptTemplate
     - Calls llm.stream(messages)
     -> answer Document

Our mini version does same but ~100 lines per class.
"""

from pathlib import Path
from typing import List, Union, Optional
from .document import Document, RetrievedDocument
from .loader import PDFLoader
from .splitter import SimpleSplitter
from .vectorstore import SimpleVectorStore, InMemoryDocStore
from .embeddings import OllamaEmbeddings, BaseEmbeddings
from .llm import OllamaLLM, PromptTemplate, DEFAULT_QA_PROMPT


# ------------------------------------------------------------------
# 1. Document Ingestor - like kotaemon's DocumentIngestor
# ------------------------------------------------------------------
class DocumentIngestor:
    """
    Combines loader + splitter. Entry point for file -> chunks.
    """

    def __init__(
        self,
        loader: Optional[PDFLoader] = None,
        splitter: Optional[SimpleSplitter] = None,
    ):
        self.loader = loader or PDFLoader()
        self.splitter = splitter or SimpleSplitter()

    def run(self, file_paths: Union[str, Path, List[Union[str, Path]]]) -> List[Document]:
        # Normalize to list
        if not isinstance(file_paths, list):
            file_paths = [file_paths]

        all_page_docs: List[Document] = []
        for fp in file_paths:
            p = Path(fp)
            if p.is_dir():
                all_page_docs.extend(self.loader.load_dir(p))
            else:
                all_page_docs.extend(self.loader.load(p))

        print(f"[Ingestor] Read {len(file_paths)} inputs -> {len(all_page_docs)} page docs")
        chunked = self.splitter(all_page_docs)
        print(f"[Ingestor] -> {len(chunked)} final chunks")
        return chunked

    def __call__(self, file_paths):
        return self.run(file_paths)


# ------------------------------------------------------------------
# 2. Vector Indexing - like kotaemon's VectorIndexing
# ------------------------------------------------------------------
class VectorIndexing:
    """
    Embeds docs and stores in vectorstore + docstore.
    """

    def __init__(
        self,
        vector_store: SimpleVectorStore,
        doc_store: InMemoryDocStore,
        embedding: BaseEmbeddings,
    ):
        self.vector_store = vector_store
        self.doc_store = doc_store
        self.embedding = embedding

    def run(self, docs: Union[Document, List[Document]]):
        if not isinstance(docs, list):
            docs = [docs]

        print(f"[Indexing] Embedding {len(docs)} docs...")
        embedded_docs = self.embedding.embed(docs)

        print(f"[Indexing] Adding to stores...")
        self.vector_store.add_documents(embedded_docs)
        self.doc_store.add(embedded_docs)

    def save(self, storage_dir: Union[str, Path]):
        storage_dir = Path(storage_dir)
        storage_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store.save(storage_dir / "vectorstore")
        self.doc_store.save(storage_dir / "docstore.pkl")
        print(f"[Indexing] Saved to {storage_dir}")

    def load(self, storage_dir: Union[str, Path]):
        storage_dir = Path(storage_dir)
        self.vector_store.load(storage_dir / "vectorstore")
        self.doc_store.load(storage_dir / "docstore.pkl")

    def __call__(self, docs):
        return self.run(docs)


# ------------------------------------------------------------------
# 3. Vector Retrieval - like kotaemon's VectorRetrieval
# ------------------------------------------------------------------
class VectorRetrieval:
    """
    Retrieves relevant docs for a question.
    Simplified: only vector search, no hybrid threading (kotaemon does threading for hybrid).
    """

    def __init__(
        self,
        vector_store: SimpleVectorStore,
        doc_store: InMemoryDocStore,
        embedding: BaseEmbeddings,
        top_k: int = 4,
    ):
        self.vector_store = vector_store
        self.doc_store = doc_store
        self.embedding = embedding
        self.top_k = top_k

    def run(self, query: Union[str, Document], top_k: Optional[int] = None, **kwargs) -> List[RetrievedDocument]:
        top_k = top_k or self.top_k
        query_text = query.text if isinstance(query, Document) else query

        print(f"[Retrieval] Query: '{query_text[:80]}...' top_k={top_k}")

        # Embed query (only first embedding needed)
        q_emb_docs = self.embedding.embed(query_text)
        q_emb = q_emb_docs[0].embedding
        assert q_emb is not None

        # Search vector store
        _, scores, ids = self.vector_store.query(embedding=q_emb, top_k=top_k, **kwargs)

        # Fetch full docs
        docs = self.doc_store.get(ids)

        # Build RetrievedDocument with scores
        retrieved: List[RetrievedDocument] = []
        for doc, score, doc_id in zip(docs, scores, ids):
            rd = RetrievedDocument(
                text=doc.text,
                metadata=doc.metadata,
                doc_id=doc.doc_id,
                embedding=doc.embedding,
                score=score,
            )
            retrieved.append(rd)

        print(f"[Retrieval] Got {len(retrieved)} docs, scores: {[round(r.score, 3) for r in retrieved]}")
        return retrieved

    def __call__(self, query, **kwargs):
        return self.run(query, **kwargs)


# ------------------------------------------------------------------
# 4. QA Pipeline - like kotaemon's AnswerWithContextPipeline
# ------------------------------------------------------------------
class AnswerWithContextPipeline:
    """
    Takes question + retrieved docs and generates answer via LLM.
    """

    def __init__(
        self,
        llm: OllamaLLM,
        qa_template: str = DEFAULT_QA_PROMPT,
        system_prompt: str = "You are a helpful assistant answering based on provided context.",
    ):
        self.llm = llm
        self.qa_template = PromptTemplate(qa_template)
        self.system_prompt = system_prompt

    def format_context(self, docs: List[RetrievedDocument]) -> str:
        """
        Format retrieved docs into context string.
        Kotaemon has format_context module handling text/table/figure modes.
        We keep simple: numbered list with source.
        """
        parts = []
        for i, doc in enumerate(docs, 1):
            src = doc.metadata.get("file_name", "unknown")
            page = doc.metadata.get("page_label", "?")
            parts.append(f"[{i}] (Source: {src}, Page: {page}, Score: {doc.score:.3f})\n{doc.text}")
        return "\n\n".join(parts)

    def run(self, question: str, docs: List[RetrievedDocument], **kwargs) -> Document:
        """
        Non-streaming answer.
        """
        if docs:
            context = self.format_context(docs)
        else:
            context = "No relevant context found."

        prompt = self.qa_template.populate(context=context, question=question)

        print(f"[QA] Generating answer with {len(docs)} context chunks...")
        answer_doc = self.llm.invoke(prompt, system_prompt=self.system_prompt)
        # Attach sources for citation
        answer_doc.metadata["sources"] = [d.to_dict() for d in docs]
        answer_doc.metadata["context"] = context
        return answer_doc

    def stream(self, question: str, docs: List[RetrievedDocument], **kwargs):
        """
        Streaming answer, yields incremental tokens like kotaemon's stream().
        """
        if docs:
            context = self.format_context(docs)
        else:
            context = "No relevant context found."

        prompt = self.qa_template.populate(context=context, question=question)

        print(f"[QA] Streaming answer with {len(docs)} chunks...")
        full = ""
        for chunk_doc in self.llm.stream(prompt, system_prompt=self.system_prompt):
            full += chunk_doc.text
            yield chunk_doc

        # Could return final full if needed

    def __call__(self, question, docs):
        return self.run(question, docs)


# ------------------------------------------------------------------
# 5. Full RAG Pipeline - TextVectorQA equivalent
# ------------------------------------------------------------------
class SimpleRAG:
    """
    Combines retrieval + QA, like kotaemon's TextVectorQA:
      retrieving_pipeline: VectorRetrieval
      qa_pipeline: AnswerWithContextPipeline

      run(question):
        docs = retrieving_pipeline(question)
        answer = qa_pipeline(question, docs)
    """

    def __init__(self, retrieval: VectorRetrieval, qa: AnswerWithContextPipeline):
        self.retrieval = retrieval
        self.qa = qa

    def ask(self, question: str, top_k: Optional[int] = None) -> tuple[Document, List[RetrievedDocument]]:
        docs = self.retrieval.run(question, top_k=top_k)
        answer = self.qa.run(question, docs)
        return answer, docs

    def ask_stream(self, question: str, top_k: Optional[int] = None):
        docs = self.retrieval.run(question, top_k=top_k)
        # First yield docs as info, then stream answer
        yield {"type": "sources", "docs": docs}
        for token_doc in self.qa.stream(question, docs):
            yield {"type": "token", "doc": token_doc}

    def run(self, question: str, **kwargs):
        return self.ask(question, **kwargs)
