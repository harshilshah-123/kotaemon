"""
loader.py - PDF ingestion.

kotaemon approach (libs/kotaemon/kotaemon/indices/ingests/files.py + loaders/):
  - KH_DEFAULT_FILE_EXTRACTORS dict maps .pdf -> PDFThumbnailReader, .docx -> UnstructuredReader, etc.
  - DocumentIngestor picks reader based on extension, uses DirectoryReader
  - Readers are thin wrappers around llama_index readers
  - Returns List[Document] with metadata like file_name, page_label

Our minimal approach:
  - Only support PDF (as requested)
  - Use pypdf directly (light, pure python, no system deps)
  - One page = one Document initially, metadata includes page number
  - Then splitter will make smaller chunks
"""
from pathlib import Path
from typing import Union, List
from .document import Document

try:
    from pypdf import PdfReader
except ImportError as e:
    raise ImportError(
        "pypdf not installed. Run: pip install pypdf\n"
        f"Original error: {e}"
    )


class PDFLoader:
    """
    Simple PDF loader inspired by kotaemon's BaseReader.
    Usage: loader = PDFLoader(); docs = loader.load("paper.pdf")
    """

    def __init__(self, extract_images: bool = False):
        # kotaemon has fancy image extraction; we skip for minimal version
        self.extract_images = extract_images

    def load(self, file_path: Union[str, Path]) -> List[Document]:
        """
        Load a single PDF into a list of Documents (one per page).
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        reader = PdfReader(str(path))
        docs: List[Document] = []

        for i, page in enumerate(reader.pages):
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""

            # Skip empty pages
            if not text.strip():
                continue

            doc = Document(
                text=text,
                metadata={
                    "file_name": path.name,
                    "file_path": str(path),
                    "page_label": i + 1,  # 1-indexed like kotaemon does
                    "page": i,
                    "type": "text",
                },
            )
            docs.append(doc)

        print(f"[Loader] {path.name}: {len(reader.pages)} pages -> {len(docs)} docs with text")
        return docs

    def load_dir(self, folder: Union[str, Path], glob_pattern: str = "*.pdf") -> List[Document]:
        """
        Load all PDFs in a folder - similar to kotaemon's DirectoryReader idea.
        """
        folder = Path(folder)
        files = list(folder.glob(glob_pattern))
        all_docs: List[Document] = []
        for f in files:
            all_docs.extend(self.load(f))
        print(f"[Loader] Total from {folder}: {len(files)} files -> {len(all_docs)} page-docs")
        return all_docs

    # To mimic kotaemon's component interface: instance is callable -> run()
    def __call__(self, file_path: Union[str, Path]) -> List[Document]:
        return self.load(file_path)

    def run(self, file_path: Union[str, Path]) -> List[Document]:
        return self.load(file_path)
