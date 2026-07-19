"""
app.py - CLI for the minimal local RAG.

Flow (mirrors kotaemon's UI flow but CLI):
  1. Ingest PDFs from ./data -> chunks
  2. Index: embed chunks -> vectorstore + docstore, save to ./storage
  3. Q&A loop: retrieve + generate answer via Ollama

Usage:
  # One-time setup
  ollama pull phi4-mini
  ollama pull nomic-embed-text
  pip install -r requirements.txt

  # Put PDFs in ./data folder
  python app.py --ingest          # ingest and build index
  python app.py --ask "What is ..."  # single question
  python app.py                   # interactive chat loop
  python app.py --gradio          # optional Gradio UI if gradio installed

This is intentionally simple to explain every part.
"""
import argparse
import sys
from pathlib import Path

# Allow running from root: python app.py
sys.path.insert(0, str(Path(__file__).parent))

import config
from mini_rag.loader import PDFLoader
from mini_rag.splitter import SimpleSplitter
from mini_rag.embeddings import OllamaEmbeddings, FastEmbedAlternative
from mini_rag.vectorstore import SimpleVectorStore, InMemoryDocStore
from mini_rag.llm import OllamaLLM
from mini_rag.pipelines import (
    DocumentIngestor,
    VectorIndexing,
    VectorRetrieval,
    AnswerWithContextPipeline,
    SimpleRAG,
)


def get_embedding_model():
    """Choose embedding backend based on config"""
    if config.USE_OLLAMA_EMBEDDING:
        return OllamaEmbeddings(
            model=config.EMBEDDING_MODEL,
            base_url=config.OLLAMA_URL,
        )
    else:
        try:
            return FastEmbedAlternative()
        except ImportError:
            print("FastEmbed not installed, falling back to Ollama embeddings")
            return OllamaEmbeddings(model=config.EMBEDDING_MODEL, base_url=config.OLLAMA_URL)


def build_pipeline():
    """Create stores + models + pipelines - reusable for ingest and QA"""
    # Stores (like kotaemon's storages - but simple in-memory)
    vector_store = SimpleVectorStore()
    doc_store = InMemoryDocStore()

    # Models - all local
    embedding_model = get_embedding_model()
    llm = OllamaLLM(
        model=config.LLM_MODEL,
        base_url=config.OLLAMA_URL,
        temperature=config.LLM_TEMPERATURE,
        num_ctx=config.LLM_NUM_CTX,
    )

    # Pipelines
    ingestor = DocumentIngestor(
        loader=PDFLoader(),
        splitter=SimpleSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
        ),
    )
    indexing = VectorIndexing(
        vector_store=vector_store,
        doc_store=doc_store,
        embedding=embedding_model,
    )
    retrieval = VectorRetrieval(
        vector_store=vector_store,
        doc_store=doc_store,
        embedding=embedding_model,
        top_k=config.TOP_K,
    )
    qa_pipeline = AnswerWithContextPipeline(llm=llm)

    rag = SimpleRAG(retrieval=retrieval, qa=qa_pipeline)

    return {
        "vector_store": vector_store,
        "doc_store": doc_store,
        "embedding": embedding_model,
        "llm": llm,
        "ingestor": ingestor,
        "indexing": indexing,
        "retrieval": retrieval,
        "qa": qa_pipeline,
        "rag": rag,
    }


def ingest(data_dir: Path, storage_dir: Path):
    """Ingest PDFs and build index"""
    pipe = build_pipeline()

    print(f"\n=== Ingestion Phase (kotaemon style) ===")
    print(f"Data dir: {data_dir}")
    print(f"Storage dir: {storage_dir}")

    data_dir.mkdir(exist_ok=True)
    storage_dir.mkdir(exist_ok=True)

    pdf_files = list(data_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {data_dir}. Put some PDFs there first!")
        # Create dummy example for demo
        print("For testing without PDFs, you can create a sample:")
        print("  echo 'Hello world...' | python -m pypdf ... (just add a PDF)")
        return

    print(f"Found {len(pdf_files)} PDFs: {[p.name for p in pdf_files]}")
    chunks = pipe["ingestor"].run(pdf_files)
    pipe["indexing"].run(chunks)
    pipe["indexing"].save(storage_dir)

    print(f"\n=== Indexing Done ===")
    print(f"Stored {len(pipe['vector_store'])} vectors to {storage_dir}")


def load_index(storage_dir: Path):
    """Load existing index from disk"""
    pipe = build_pipeline()
    pipe["indexing"].load(storage_dir)
    # Retrieval shares same stores, so after load it's ready
    # Need to point retrieval's stores to loaded ones (they are same objects)
    # Actually indexing.load loads into vector_store and doc_store objects we already have
    print(f"Loaded index: {len(pipe['vector_store'])} vectors, {len(pipe['doc_store'].docs)} docs")
    if len(pipe["vector_store"]) == 0:
        print("WARNING: No vectors loaded. Run --ingest first.")
    return pipe


def ask_question(question: str, storage_dir: Path, top_k: int = None):
    pipe = load_index(storage_dir)
    top_k = top_k or config.TOP_K

    print(f"\n=== Q&A ===")
    print(f"Q: {question}\n")

    answer, sources = pipe["rag"].ask(question, top_k=top_k)

    print(f"\nA: {answer.text}\n")
    print(f"--- Sources ({len(sources)}) ---")
    for i, src in enumerate(sources, 1):
        meta = src.metadata
        print(f"[{i}] {meta.get('file_name')} p.{meta.get('page_label')} score={src.score:.3f}")
        # Show snippet
        snippet = src.text[:200].replace("\n", " ")
        print(f"    {snippet}...\n")

    return answer, sources


def interactive_loop(storage_dir: Path):
    pipe = load_index(storage_dir)
    if len(pipe["vector_store"]) == 0:
        print("\nNo index found. Run: python app.py --ingest")
        return

    print("\n=== Interactive Local RAG ===")
    print(f"LLM: {config.LLM_MODEL}, Embed: {config.EMBEDDING_MODEL}")
    print("Type your question, 'sources' to toggle showing sources, 'quit' to exit.\n")

    show_sources = True

    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting...")
            break

        if not q:
            continue
        if q.lower() in ("quit", "exit", "q"):
            break
        if q.lower() == "sources":
            show_sources = not show_sources
            print(f"Show sources: {show_sources}")
            continue

        print("\nAssistant: ", end="", flush=True)
        # Stream answer
        full_answer = ""
        sources = None

        # First get sources
        sources = pipe["retrieval"].run(q)

        # Then stream
        for chunk in pipe["qa"].stream(q, sources):
            token = chunk.text
            print(token, end="", flush=True)
            full_answer += token
        print("\n")

        if show_sources and sources:
            print("--- Sources ---")
            for i, s in enumerate(sources, 1):
                print(f"[{i}] {s.metadata.get('file_name')} p.{s.metadata.get('page_label')} (score {s.score:.3f})")
            print()


def gradio_ui(storage_dir: Path):
    """Optional Gradio UI - similar spirit to kotaemon's Gradio UI"""
    try:
        import gradio as gr
    except ImportError:
        print("Gradio not installed: pip install gradio")
        return

    pipe = load_index(storage_dir)

    def respond(question, history, top_k):
        if not question:
            return "", history
        sources = pipe["retrieval"].run(question, top_k=top_k)
        answer_doc = pipe["qa"].run(question, sources)

        # Format sources for display
        source_text = "\n\n".join(
            [f"**[{i}] {s.metadata.get('file_name')} p.{s.metadata.get('page_label')} (score={s.score:.3f})**\n{s.text[:500]}..."
             for i, s in enumerate(sources, 1)]
        )
        history = history + [(question, answer_doc.text + f"\n\n---\n**Sources:**\n{source_text}")]
        return "", history

    with gr.Blocks(title="Mini Local RAG (kotaemon-inspired)") as demo:
        gr.Markdown(
            """
            # Mini Local RAG - kotaemon inspired, Ollama local
            - LLM: `phi4-mini` or `llama3.1:8b` via Ollama
            - Embedding: `nomic-embed-text` via Ollama (local)
            - No cloud API, fully offline after model pull
            """
        )
        chatbot = gr.Chatbot(height=500)
        with gr.Row():
            msg = gr.Textbox(label="Your question", placeholder="Ask about your PDFs...", scale=4)
            topk = gr.Slider(1, 10, value=config.TOP_K, step=1, label="top_k")
        send = gr.Button("Send")
        clear = gr.Button("Clear")

        send.click(respond, [msg, chatbot, topk], [msg, chatbot])
        msg.submit(respond, [msg, chatbot, topk], [msg, chatbot])
        clear.click(lambda: None, None, chatbot, queue=False)

    demo.launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Minimal Local RAG inspired by kotaemon")
    parser.add_argument("--ingest", action="store_true", help="Ingest PDFs from ./data and build index")
    parser.add_argument("--ask", type=str, help="Ask a single question")
    parser.add_argument("--data", type=str, default=str(Path(__file__).parent / "data"), help="Data folder with PDFs")
    parser.add_argument("--storage", type=str, default=str(Path(__file__).parent / "storage"), help="Storage folder")
    parser.add_argument("--top-k", type=int, default=None, help="Number of chunks to retrieve")
    parser.add_argument("--gradio", action="store_true", help="Launch Gradio UI")

    args = parser.parse_args()

    data_dir = Path(args.data)
    storage_dir = Path(args.storage)

    if args.ingest:
        ingest(data_dir, storage_dir)
    elif args.ask:
        ask_question(args.ask, storage_dir, top_k=args.top_k)
    elif args.gradio:
        gradio_ui(storage_dir)
    else:
        # Default: interactive loop (if index exists else prompt ingest)
        if not (storage_dir / "vectorstore.json").exists():
            print(f"No index at {storage_dir}. Attempting ingest from {data_dir} first...")
            ingest(data_dir, storage_dir)
        interactive_loop(storage_dir)
