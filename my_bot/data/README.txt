Put your PDFs here.

Bot will:
- On first run, ingest all *.pdf in this folder
- Split into chunks, embed via Ollama nomic-embed-text (local)
- Save index to ../storage/

If you have no PDFs, bot auto-creates demo.pdf if reportlab installed.
Or you can run:

  pip install reportlab
  python -c "from reportlab.pdfgen import canvas; c=canvas.Canvas('data/demo.pdf'); c.drawString(100,750,'Hello RAG'); c.save()"

Then: python bot.py --ingest
