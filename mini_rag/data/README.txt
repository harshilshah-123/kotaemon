Put your PDFs here.
If you have no PDFs for testing, run:

  python - << 'PY'
  from reportlab.pdfgen import canvas
  c = canvas.Canvas("data/sample.pdf")
  c.drawString(100, 750, "The Eiffel Tower is in Paris, France. Built in 1889.")
  c.drawString(100, 730, "Python was created by Guido van Rossum in 1991.")
  c.drawString(100, 710, "Kotaemon is an open-source RAG UI for document Q&A.")
  c.save()
  PY

Or use any PDF you have.
