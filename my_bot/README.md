# My Bot - Single File Local RAG (Kotaemon Inspired)

> **One folder, one file to run**: `python my_bot/bot.py` - that's it. Interactive bot starts!

This is a **minimal, standalone, 100% local** RAG bot inspired by how `kotaemon` structures its code, but simplified to **one file** so you can understand and explain every part.

---

## Quick Start (30 seconds)

```bash
# 1. One-time: Install Ollama from https://ollama.com
# 2. Pull local models (2-4GB, free, offline after download)
ollama pull phi4-mini
ollama pull nomic-embed-text
ollama serve   # keep running in background

# 3. Install tiny deps
pip install pypdf requests numpy

# 4. Put your PDFs in my_bot/data/ (or it auto-creates demo.pdf if you have reportlab)
mkdir -p my_bot/data
cp your_papers/*.pdf my_bot/data/

# 5. RUN - this ingests and starts bot
python my_bot/bot.py

# For single question:
python my_bot/bot.py --ask "What is this document about?"

# Force re-ingest:
python my_bot/bot.py --ingest
```

That's it - bot starts chatting, streams answers, shows sources.

---

## File Structure

```
my_bot/
├── bot.py          # <-- SINGLE FILE BOT (400 lines, everything)
├── README.md       # this file - explanation
├── data/           # put PDFs here
│   └── README.txt
└── storage/        # auto-created index (embeddings.npy + docs.json)
```

Only `bot.py` matters. Everything else is data.

---

## How Kotaemon Structures RAG vs How This Bot Does It

I studied `libs/kotaemon/kotaemon/` (your cloned repo) and mapped it:

| Kotaemon Concept | File in Kotaemon | What It Does | Our Single-File Equivalent |
|------------------|------------------|--------------|----------------------------|
| **Document** | `base/schema.py` | Data carrier: `text, metadata, embedding, doc_id, channel`. Inherited from llama_index. Subclasses `DocumentWithEmbedding`, `RetrievedDocument` | `@dataclass Document` line 80: just `text, metadata, doc_id, embedding, score` |
| **Loader** | `loaders/base.py` + `indices/ingests/files.py` | `KH_DEFAULT_FILE_EXTRACTORS = {".pdf": PDFThumbnailReader}`. `DocumentIngestor._get_reader()` picks reader by extension, uses `DirectoryReader` -> `List[Document]` with `file_name, page_label` | `load_pdfs()` line 92: `pypdf.PdfReader` -> one `Document` per page, metadata `file_name, page` |
| **Splitter** | `indices/splitters/__init__.py` | `TokenSplitter(chunk_size=1024, overlap=256, separator="\n\n")` wraps `llama_index TokenTextSplitter` | `split_text()` line 130 + `split_docs()` line 155: sliding window 800 chars, 150 overlap, breaks at `\n` or `. ` |
| **Embeddings** | `embeddings/fastembed.py` | `FastEmbedEmbeddings(model="BAAI/bge-small-en-v1.5")` -> `client.embed([text], batch_size=256)` -> `DocumentWithEmbedding` | `embed_ollama()` line 175: `POST /api/embed` to Ollama `nomic-embed-text` (local BGE equivalent), batch 16, fallback dummy embeddings if Ollama down |
| **VectorStore** | `storages/vectorstores/in_memory.py` + `simple_file` | `InMemoryVectorStore` numpy cosine, `add(embeddings, ids)` + `query(embedding, top_k)` -> `(embs, scores, ids)`. `SimpleFileVectorStore` adds save/load | `class VectorStore` line 215: same API, `add(docs)`, `search(query_emb)` cosine, `save()` to `.npy` + `.json`, `load()` |
| **QA** | `indices/qa/citation_qa.py` | `AnswerWithContextPipeline` has `DEFAULT_QA_TEXT_PROMPT = "Use context...\n{context}\nQuestion: {question}\nAnswer:"`, builds `messages=[SystemMessage, HumanMessage(prompt)]`, calls `llm.stream(messages)` | `ask_ollama()` line 290 + `ask_ollama_stream()` line 305: same prompt template `QA_PROMPT`, calls Ollama `POST /api/chat` with `phi4-mini` |
| **Full Pipeline** | `indices/vectorindex.py` `TextVectorQA(retrieving, qa)` | `retrieving_pipeline(question)` -> docs, `qa_pipeline(question, docs)` -> answer | `main()` line 340: `load_or_ingest()` + `vs.search()` + `ask_ollama_stream()` loop |

**Core idea preserved**: `Loader -> Splitter -> Embeddings -> VectorStore -> Retrieval -> QA`. Just without `BaseComponent` inheritance and heavy llama_index deps.

---

## Walk Through Every Part of bot.py (for explanation)

**1. CONFIG (top)**: Ollama URL, model names, chunk sizes. Like `flowsettings.py` but 5 lines.

**2. Document dataclass**: The only data structure. Everything passes `List[Document]`. Simple enough to explain.

**3. load_pdfs()**: Reads PDFs via `pypdf`. Kotaemon uses `PDFThumbnailReader` and `DirectoryReader`, we do same loop but direct.

**4. split_text() + split_docs()**: Takes long page text, returns overlapping chunks. Kotaemon tries separators `["\n\n", "\n", ".", " "]`, we do same idea but char-based (no tiktoken needed).

**5. embed_ollama()**: Batch calls `http://localhost:11434/api/embed` with `nomic-embed-text`. This replaces kotaemon's `FastEmbed` (which uses ONNX) or `OpenAIEmbeddings`. No API key, local. If Ollama not running, deterministic dummy vectors via `hash(text)` so rest of pipeline still demos.

**6. VectorStore**: Holds `self.docs` + `self.embeddings` numpy array. `search()` does `cosine = dot(normalized)`, `argsort()[::-1]` top_k. Kotaemon's `InMemoryVectorStore` does exactly same. `save/load` to disk so you don't re-embed every time.

**7. ask_ollama()**: Formats context like kotaemon's `format_context()` - numbered list `[1] file p.page (score): text`. Builds prompt `QA_PROMPT.format(context, question)`, calls Ollama chat API. Streaming yields tokens one by one.

**8. ingest() / load_or_ingest()**: Orchestrates: load -> split -> embed -> add -> save. Like `VectorIndexing`.

**9. main() interactive loop**: Like kotaemon's Gradio chat but CLI. Embed question, search, stream answer, show sources.

---

## Why Ollama (not cloud)?

Kotaemon supports `OpenAI, AzureOpenAI, Cohere` plus local `ollama, llama-cpp-python` (see `docs/local_model.md`).

Your requirement: **no cloud API, small local model**. So we use:
- `phi4-mini` (3.8B, ~2GB) - Microsoft Phi-4 mini, excellent for Q&A, fast CPU
- Alternative: `llama3.1:8b` (8B, ~4.5GB) if you have RAM
- `nomic-embed-text` (137M, 768 dims, 274MB) - trained for RAG, local drop-in for `BAAI/bge-small-en-v1.5` that kotaemon uses

All run at `http://localhost:11434`, no key.

---

## How to Explain in Interview

> "I looked at kotaemon's RAG: BaseComponent with Document carrier, Loaders mapping extension to readers, TokenSplitter 1024/256, FastEmbed local embeddings, InMemoryVectorStore with cosine search returning (embs, scores, ids), hybrid retrieval with threading, and AnswerWithContextPipeline building prompt with context and streaming via llm.stream. I built a single-file version preserving that separation: PDFLoader with pypdf, SimpleSplitter sliding window with overlap, OllamaEmbeddings calling local nomic-embed-text via /api/embed, VectorStore numpy cosine saving to .npy/.json, and OllamaLLM calling phi4-mini via /api/chat. Flow is ingest PDFs -> chunk -> embed locally -> store -> embed question -> cosine top_k -> build prompt with sources -> stream answer. One file bot.py, 400 lines, every step commented, runs fully offline after model pull."

---

## Troubleshooting

- `Ollama not reachable`: `ollama serve` in one terminal, `ollama pull phi4-mini` and `ollama pull nomic-embed-text`
- `No PDFs`: Put PDFs in `my_bot/data/` or `pip install reportlab` and bot will auto-create demo.pdf
- `Module missing`: `pip install pypdf requests numpy`
- Slow LLM: `phi4-mini` is fastest; `llama3.1:8b` better quality but slower CPU

---

## License

MIT for this bot. Kotaemon repo itself has its own license (see root LICENSE.txt).
