import fitz
from pathlib import Path


def load_pdf(pdf_path):
    """
    Load a PDF and return a list of pages with metadata.
    """

    pdf = fitz.open(pdf_path)

    pages = []

    for page_num, page in enumerate(pdf):
        pages.append(
            {
                "source": Path(pdf_path).name,
                "page": page_num + 1,
                "text": page.get_text()
            }
        )

    return pages
