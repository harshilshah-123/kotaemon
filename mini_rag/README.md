# Mini Local RAG — Inspired by Kotaemon, 100% Local with Ollama

> **Goal**: Build a minimal, explainable standalone RAG that you can understand and teach, using **only local models** (no OpenAI, no paid embedding API). Inspired by how `kotaemon` structures its pipeline.

---

## 1. How Kotaemon Structures RAG

I explored `libs/kotaemon/kotaemon/` and here’s the high-level architecture:

```
BaseComponent (all inherit run()/flow() + caching/logging via theflow)
│
├── Document (base/schema.py)
│   - Inherited from llama_index Document
│   - Holds text, metadata, embedding, doc_id, content, channel
│   - Subclasses: DocumentWithEmbedding, RetrievedDocument (adds score)
│
├── Loaders (loaders/base.py)
│   - AutoReader, LIReaderMixin wrappers around llama_index readers
│   - Concrete readers: PDFReader, UnstructuredReader, etc.
│   - Returns List[Document] with metadata file_name, page_label
│
├── Splitters (indices/splitters/__init__.py)
│   - TokenSplitter wraps llama_index TokenTextSplitter (1024 chunk, 256 overlap)
│   - SentenceWindowSplitter
│   - Input List[Document] -> Output List[Document] chunks, preserves metadata
│
├── Embeddings (embeddings/)
│   - BaseEmbeddings with invoke() -> List[DocumentWithEmbedding]
│   - Impls: OpenAIEmbeddings, FastEmbedEmbeddings (local BAAI/bge-small-en), TEI, VoyageAI
│   - FastEmbed is kotaemon’s local option: `TextEmbedding(model_name="BAAI/bge-small-en-v1.5")`
│
├── Storages (storages/)
│   - DocStores: InMemoryDocumentStore, SimpleFileDocumentStore, Elasticsearch, LanceDB
│   - VectorStores: InMemoryVectorStore (numpy cosine), SimpleFileVectorStore, Chroma, Qdrant, Milvus
│   - Methods: add(embeddings, ids), query(embedding, top_k, doc_ids) -> (embs, scores, ids)
│
├── Ingest + Index (indices/ingests/files.py + indices/vectorindex.py)
│   - DocumentIngestor:
│       - Maps extension -> reader via KH_DEFAULT_FILE_EXTRACTORS
│       - Uses DirectoryReader
│       - Then text_splitter + optional doc_parsers
│       - Returns chunked nodes
│   - VectorIndexing:
│       - Embedding + vector_store.add() + doc_store.add() + write_chunk_to_file()
│       - run(text: str|List[str]|Document|List[Document])
│
├── Retrieval (indices/vectorindex.py VectorRetrieval)
│   - Converts to embedding, queries vector_store + doc_store
│   - Three modes: vector, text, hybrid (runs both in threading.Thread)
│   - Optional rerankers: LLMReranking, Cohere, etc.
│   - Handles thumbnails, scores, filtering
│
└── QA (indices/qa/citation_qa.py AnswerWithContextPipeline)
    - PromptTemplates: DEFAULT_QA_TEXT_PROMPT, TABLE, FIGURE, CHATBOT
    - get_prompt() populates {context, question, lang}
    - Streams via self.llm.stream(messages=[SystemMessage, HumanMessage...])
    - Optional citation + mindmap in parallel threads
    - Returns Document with metadata citation, qa_score, etc.

Full RAG = TextVectorQA: retrieving_pipeline + qa_pipeline
```

**Key Design Ideas to Keep:**
- Everything is a `BaseComponent` with `run()` -> composable flow
- Data carrier is `Document` everywhere (tolerant input types, single output)
- Separation: Loader -> Splitter -> Embeddings -> VectorStore/DocStore -> Retrieval -> QA
- Hybrid retrieval + reranking for quality
- Storage abstraction allows swapping DBs

**What We Simplify:**
- No llama_index / LangChain heavy deps
- No BaseComponent inheritance (just callable classes with `run()`)
- Only PDF support (user request)
- Only Ollama for both LLM and embeddings (no cloud)
- In-memory vectorstore + pickle/json file persistence (no Qdrant/Chroma needed)
- Single character splitter instead of token splitter (no tiktoken)

---

## 2. Our Minimal Design (Local Only)

```
mini_rag/
├── config.py                # All local models, Ollama URL
├── mini_rag/
│   ├── document.py          # Document dataclass (kotaemon's base/schema.py simplified)
│   ├── loader.py            # PDFLoader via pypdf (kotaemon's BaseReader simplified)
│   ├── splitter.py          # SimpleSplitter sliding window (kotaemon's TokenSplitter simplified)
│   ├── embeddings.py        # OllamaEmbeddings via /api/embed (kotaemon's FastEmbedEmbeddings simplified)
│   ├── vectorstore.py       # SimpleVectorStore cosine + InMemoryDocStore (kotaemon's storages simplified)
│   ├── llm.py               # OllamaLLM via /api/chat + PromptTemplate (kotaemon's ChatLLM simplified)
│   └── pipelines.py         # DocumentIngestor, VectorIndexing, VectorRetrieval, QA, SimpleRAG (kotaemon's indices/)
├── app.py                   # CLI: ingest, ask, interactive, optional gradio (kotaemon's app flow)
├── simple_rag.py            # Single-file version (~250 lines) that does everything
├── requirements.txt
└── data/ & storage/          # PDFs input, index output
```

### Flow Comparison

| Step | Kotaemon | Mini |
|------|----------|------|
| Load | `DirectoryReader(file_extractor={.pdf: PDFThumbnailReader()})` | `PDFLoader().load("file.pdf")` via `pypdf` |
| Split | `TokenSplitter(chunk_size=1024, overlap=256)` wraps llamaindex | `SimpleSplitter(chunk_size=800, overlap=150)` char sliding window |
| Embed | `FastEmbedEmbeddings("BAAI/bge-small-en-v1.5")` or OpenAI | `OllamaEmbeddings("nomic-embed-text")` calls `POST /api/embed` locally |
| Store | `ChromaVectorStore` + `InMemoryDocumentStore` | `SimpleVectorStore` numpy cosine + `InMemoryDocStore` dict, save to `.npy`+`.json` |
| Retrieve | `VectorRetrieval` hybrid vector+text threads + rerankers | `VectorRetrieval` vector cosine only, top_k |
| QA | `AnswerWithContextPipeline` prompt template + `llm.stream(messages)` | Same prompt idea + `OllamaLLM.stream(prompt)` |
| Orchestration | `TextVectorQA(retrieving_pipeline, qa_pipeline)` | `SimpleRAG(retrieval, qa)` |

---

## 3. Installation (Fully Local)

### Prereq: Ollama

```bash
# Install Ollama https://ollama.com
# Then pull models (one-time, ~2-4GB each)
ollama pull phi4-mini          # LLM for Q&A, tiny ~ quiet good
# alternative: ollama pull llama3.1:8b   # bigger but better
ollama pull nomic-embed-text   # embedding, 274M

# Check
ollama list
# Should show phi4-mini and nomic-embed-text
```

### Python env

```bash
pip install -r requirements.txt
# minimal: pypdf, numpy, requests, tqdm
```

### Put PDFs

```bash
mkdir -p data
cp your_papers/*.pdf data/
```

---

## 4. Usage

### Option A: Modular version (easier to explain each component)

```bash
# Ingest: PDF -> chunks -> embed via Ollama -> save to storage/
python app.py --ingest

# Ask single question
python app.py --ask "What is the main contribution of the paper?"

# Interactive chat (streams answers)
python app.py

# Optional Gradio UI (like kotaemon UI)
pip install gradio
python app.py --gradio
```

### Option B: Single-file version (easiest to read end-to-end)

```bash
python simple_rag.py --ingest
python simple_rag.py --ask "Summarize the PDF"
python simple_rag.py   # interactive loop
```

Both versions do:
1. Load: each PDF page -> Document with metadata file_name, page_label
2. Split: page text -> overlapping chunks (800 chars, 150 overlap)
3. Embed: each chunk via `POST http://localhost:11434/api/embed` using `nomic-embed-text`
4. Store: in-memory numpy array + save `storage/embeddings.npy` + `docs.json`
5. Retrieve: embed question, cosine similarity to chunks, top 4
6. QA: build prompt `Context: [chunks]\nQuestion: ...\nAnswer:` and call `POST /api/chat` with `phi4-mini`

---

## 5. How Each File Maps to Kotaemon (for your explanation)

**`document.py`**
- Kotaemon’s `base/schema.py` Document inherits llama_index and has many fields. We reimplement as simple `@dataclass` with `text, metadata, doc_id, embedding, score`. Enough to be the data carrier.

**`loader.py`**
- Kotaemon has `KH_DEFAULT_FILE_EXTRACTORS` mapping extensions to readers, and `DocumentIngestor._get_reader()` picks based on extension. We simplify to `PDFLoader` using `pypdf.PdfReader` directly, one page = one Document, `metadata = {file_name, page_label}`.

**`splitter.py`**
- Kotaemon’s `TokenSplitter` wraps `llama_index.core.text_splitter.TokenTextSplitter` with chunk_size 1024, overlap 256, backup_separators. We do same idea with pure Python: sliding window over characters, look back for `\n` or `. ` to avoid cutting mid-sentence, create new Documents with `chunk_index`.

**`embeddings.py`**
- Kotaemon’s `FastEmbedEmbeddings` does `client_.embed([doc.content], batch_size=256)` and returns `DocumentWithEmbedding`. Our `OllamaEmbeddings` does similar but calls Ollama’s local HTTP API (`/api/embed`) instead of local ONNX. Interface same: `embed(text) -> List[Document]` with embedding set. Includes batching and fallback dummy embedding if Ollama down.

**`vectorstore.py`**
- Kotaemon’s `InMemoryVectorStore` stores embeddings numpy and queries via cosine. `SimpleFileVectorStore` adds save/load. We merge into `SimpleVectorStore` with `add(embeddings, ids)`, `query(embedding, top_k)` returning `(embs, scores, ids)` same signature, plus `save()` to `.npy`+`.json`. `InMemoryDocStore` is dict `doc_id -> Document` like kotaemon’s.

**`llm.py`**
- Kotaemon’s `BaseLLM` has `invoke()`, `stream()`, `ainvoke()`. `OllamaLLM` builds messages `[SystemMessage, HumanMessage]` and calls LLM. We build same but via direct `requests.post` to `/api/chat`. `PromptTemplate` with `.populate(context, question)` mirrors kotaemon’s template.

**`pipelines.py`**
- `DocumentIngestor` = kotaemon’s `DocumentIngestor`: loader + splitter
- `VectorIndexing` = kotaemon’s `VectorIndexing`: embed + add to both stores
- `VectorRetrieval` = kotaemon’s `VectorRetrieval`: embed query -> vector_store.query -> doc_store.get -> RetrievedDocument with score. Kotaemon does hybrid threading; we do vector only for simplicity but leave hook for keyword search.
- `AnswerWithContextPipeline` = kotaemon’s `AnswerWithContextPipeline`: format_context (numbered with source/page/score) + PromptTemplate + llm call
- `SimpleRAG` = `TextVectorQA`: composes retrieval + qa, method `ask()`

**`app.py` / `simple_rag.py`**
- Kotaemon’s `app.py` is Gradio UI with multi-user, file upload, chat panel, citations. Our `app.py` is CLI with same flow but minimal: ingest folder, save index, loop Q&A, optional Gradio toggle.

---

## 6. Why Ollama Instead of Cloud

- Kotaemon supports OpenAI, Azure, Cohere, etc. but also local via `ollama` and `llama-cpp-python` (see docs/local_model.md).
- Requirement here: **no cloud API**. So we use:
  - `phi4-mini`: 3.8B, Phi-4 small, great for Q&A, ~2GB, fast on CPU
  - `llama3.1:8b`: alternative if you have more RAM
  - `nomic-embed-text`: 137M, 768 dims, trained for RAG, perfect local replacement for `BAAI/bge-small-en-v1.5` which kotaemon uses via FastEmbed
- Both run at `http://localhost:11434`, no API key.

If Ollama not available, code falls back to dummy embeddings (so app still runs) or you can switch `config.py` to `USE_OLLAMA_EMBEDDING=False` and `pip install fastembed` to use kotaemon’s original local embedding approach.

---

## 7. What You Can Explain

In an interview / teaching:

> "I studied kotaemon’s RAG architecture: it has a BaseComponent with a Document carrier, Loaders that turn files into Documents, Splitters that chunk, Embeddings that vectorize, VectorStore+DocStore for storage, VectorRetrieval with hybrid search, and AnswerWithContextPipeline that prompts the LLM with context. I built a minimal version with same separation but local-only: PDFLoader with pypdf, SimpleSplitter with overlap, OllamaEmbeddings calling local Ollama `nomic-embed-text`, SimpleVectorStore doing numpy cosine similarity and saving to disk, and OllamaLLM calling `phi4-mini` via `/api/chat`. The whole flow is ingest -> embed -> store -> retrieve top-k -> build prompt with sources -> generate answer. Single file `simple_rag.py` shows it end-to-end in 250 lines, modular version shows how it maps to kotaemon’s components, and all comments explain each step without copying large blocks."

---

## 8. Next Improvements (if you want to extend)

- Add hybrid retrieval: combine vector cosine + keyword BM25 (kotaemon does this threaded)
- Add reranker: simple cross-encoder via `sentence-transformers` `CrossEncoder`
- Add citation highlighting like kotaemon’s `find_text` for PDF viewer
- Add Gradio file upload UI like kotaemon’s chat tab
- Swap `SimpleSplitter` to `RecursiveCharacterTextSplitter` style
- Persistent DB: replace `SimpleVectorStore` with `Chroma` or `Qdrant` if you grow

But for learning, current version is enough.

---

## License

This minimal example is MIT, original kotaemon inspiration is at https://github.com/Cinnamon/kotaemon (check its license for main repo).
