"""
example_usage.py - Show how to use mini_rag components individually.

This mirrors how you'd use kotaemon components in a notebook/script.

kotaemon typical usage (from docs):
  from kotaemon.indices.ingests import DocumentIngestor
  from kotaemon.indices import VectorIndexing, VectorRetrieval
  from kotaemon.embeddings import FastEmbedEmbeddings
  from kotaemon.storages import InMemoryDocumentStore, ChromaVectorStore
  from kotaemon.llms import OllamaChat

  ingestor = DocumentIngestor()
  docs = ingestor(["paper.pdf"])
  ...

Our mini version similar but simpler names.
"""

from pathlib import Path
from mini_rag.loader import PDFLoader
from mini_rag.splitter import SimpleSplitter
from mini_rag.embeddings import OllamaEmbeddings
from mini_rag.vectorstore import SimpleVectorStore, InMemoryDocStore
from mini_rag.llm import OllamaLLM
from mini_rag.pipelines import DocumentIngestor, VectorIndexing, VectorRetrieval, AnswerWithContextPipeline, SimpleRAG
import config

def demo_step_by_step():
    print("=== Step-by-step demo (shows each kotaemon-inspired component) ===\n")

    # 1. Load (like kotaemon's PDFReader)
    print("1. LOADER - PDF -> Page Docs")
    loader = PDFLoader()
    # For demo without PDF, create dummy docs
    data_dir = Path("./data")
    if not list(data_dir.glob("*.pdf")):
        print("  No PDFs, using dummy docs for demo")
        from mini_rag.document import Document
        page_docs = [
            Document(text="The Eiffel Tower is in Paris and was built in 1889 by Gustave Eiffel.", metadata={"file_name": "dummy.pdf", "page": 1}),
            Document(text="Python is a programming language created by Guido van Rossum in 1991.", metadata={"file_name": "dummy.pdf", "page": 2}),
        ]
    else:
        page_docs = loader.load_dir(data_dir)
    print(f"  Got {len(page_docs)} page docs\n")

    # 2. Split (like kotaemon's TokenSplitter)
    print("2. SPLITTER - Page Docs -> Chunks")
    splitter = SimpleSplitter(chunk_size=200, chunk_overlap=30)
    chunks = splitter(page_docs)
    print(f"  {len(chunks)} chunks, first chunk preview: {chunks[0].text[:100]}...\n")

    # 3. Embed (like kotaemon's FastEmbedEmbeddings)
    print("3. EMBEDDINGS - Chunks -> Vectors via Ollama")
    print(f"  Model: {config.EMBEDDING_MODEL} at {config.OLLAMA_URL}")
    print(f"  If Ollama not running, will fallback to dummy vectors")
    emb_model = OllamaEmbeddings(model=config.EMBEDDING_MODEL)
    embedded = emb_model.embed(chunks)
    print(f"  First vector dim: {len(embedded[0].embedding)}, sample: {embedded[0].embedding[:5]}\n")

    # 4. Store (like kotaemon's VectorStore + DocStore)
    print("4. VECTORSTORE + DOCSTORE - Save vectors")
    vstore = SimpleVectorStore()
    dstore = InMemoryDocStore()
    vstore.add_documents(embedded)
    dstore.add(embedded)
    print(f"  Stored {len(vstore)} vectors\n")

    # 5. Retrieval (like kotaemon's VectorRetrieval)
    print("5. RETRIEVAL - Query -> Relevant Docs")
    retrieval = VectorRetrieval(vstore, dstore, emb_model, top_k=2)
    query = "Where is Eiffel Tower?"
    hits = retrieval.run(query)
    print(f"  Query: '{query}'")
    for i, h in enumerate(hits):
        print(f"  [{i+1}] score={h.score:.3f} file={h.metadata.get('file_name')} text={h.text[:80]}...")
    print()

    # 6. QA (like kotaemon's AnswerWithContextPipeline)
    print("6. QA - Context + Question -> Answer via Ollama LLM")
    print(f"  LLM: {config.LLM_MODEL}")
    llm = OllamaLLM(model=config.LLM_MODEL)
    qa = AnswerWithContextPipeline(llm)
    try:
        answer = qa.run(query, hits)
        print(f"  Answer: {answer.text}\n")
    except Exception as e:
        print(f"  LLM call failed (is Ollama running? ollama pull {config.LLM_MODEL}): {e}")
        print("  But retrieval worked - that's the RAG part!\n")

    # 7. Full RAG (like kotaemon's TextVectorQA)
    print("7. FULL RAG PIPELINE - SimpleRAG")
    rag = SimpleRAG(retrieval, qa)
    try:
        ans, docs = rag.ask("What is Python?")
        print(f"  Q: What is Python?\n  A: {ans.text[:200]}...\n")
    except Exception as e:
        print(f"  Skipped LLM part: {e}")

if __name__ == "__main__":
    demo_step_by_step()
