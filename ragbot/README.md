# ragbot: a tiny, fully local PDF chatbot

`ragbot` is a small example of **RAG**, short for Retrieval-Augmented Generation. Drop PDFs into `data/`, then ask questions about them in a terminal. Instead of hoping a chat model already knows your documents, the program finds relevant passages first and gives those passages to the model when it writes an answer.

It is designed for learning, not for a large production deployment. The complete pipeline is in **one readable file**, `bot.py`.

## Privacy and offline use

After the one-time installation and model downloads, this project works with the internet disconnected. It sends PDF text only to **Ollama running on `localhost`** (your own machine). It has no API keys, cloud API calls, telemetry, web search, or external database.

Ollama models must be downloaded before going offline. This example uses:

- `nomic-embed-text` to turn text into search-friendly numbers
- `phi4-mini` to write answers

You may change the `EMBED_MODEL` and `CHAT_MODEL` settings at the top of `bot.py` to models you have pulled locally. Use an embedding-capable model for `EMBED_MODEL` and a chat-capable model for `CHAT_MODEL`.

## Install and run

1. Install [Ollama](https://ollama.com/) for your operating system and make sure its local server is running. Ollama installation and pulling models are the only steps that may need internet.
2. In a terminal, download the two local models:

   ```bash
   ollama pull nomic-embed-text
   ollama pull phi4-mini
   ```

3. From this `ragbot` folder, optionally create and activate a Python virtual environment, then install the small Python dependencies:

   ```bash
   python -m venv .venv
   # macOS/Linux:
   source .venv/bin/activate
   # Windows PowerShell:
   # .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

4. Put one or more `.pdf` files directly in `data/`.
5. Build a fresh index and start chatting:

   ```bash
   python bot.py --rebuild
   ```

6. Type a question at `You:`. Type `quit` to leave.

On later runs, `python bot.py` reuses `data/ragbot.sqlite3`, the local saved index. If you add, remove, or edit PDFs, run `python bot.py --rebuild` again. The database is generated locally and can safely be deleted to start over. Scanned/image-only PDFs need OCR before `pypdf` can extract their text.

## How it works, step by step

1. **Ingestion:** `bot.py` looks for PDFs in `data/`, reads them one page at a time, and records each file name and page number.
2. **Chunking:** It splits each page into short, slightly overlapping groups of words. A short passage is easier to match to a focused question than a whole PDF. The overlap avoids cutting an idea exactly at a boundary.
3. **Embedding:** Ollama's local embedding model changes each chunk into a list of numbers (an embedding). Similar meanings tend to have nearby number lists. The script saves text, source details, and vectors in one SQLite file under `data/`.
4. **Retrieval:** For every question, it makes another local embedding. It compares that vector with all saved chunk vectors using cosine similarity, then selects the four closest passages.
5. **Answer generation:** The four passages and their source labels are put into a clear prompt for the local chat model. The model is told to use only that context and say when the PDFs do not contain an answer.

## A guided tour of `bot.py`

- **1. Settings** names the local models and the few knobs that control chunk length and number of retrieved results.
- **2. PDF ingestion and chunking** reads PDF pages and breaks their extracted text into overlapping passages.
- **3. Local embeddings and vector storage** asks local Ollama for vectors and saves the result in a simple SQLite table. No separate vector-database server is required.
- **4. Retrieval (vector search)** embeds a question and ranks every saved passage by semantic similarity. This direct approach is intentionally easy to inspect, though not meant for millions of chunks.
- **5. Answer generation with Ollama** builds the context-grounded prompt and calls the local chat model.
- **6. Command-line chat loop** handles `--rebuild`, checks Ollama is available, and provides the question/answer terminal interface.

## Files

```text
ragbot/
├── bot.py             # the entire pipeline
├── requirements.txt   # Python packages to install
├── README.md          # this guide
└── data/              # put PDFs here; the generated local index also lives here
```
