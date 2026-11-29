from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class DocumentPage:
    page_number: int
    content: str


class PDFLoader:

    @staticmethod
    def load(file_path: str) -> list[DocumentPage]:

        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError(
                f"Document not found: {file_path}"
            )

        reader = PdfReader(path)

        pages: list[DocumentPage] = []

        for page_number, page in enumerate(
            reader.pages,
            start=1
        ):

            text = page.extract_text() or ""

            text = text.strip()

            if not text:
                continue

            pages.append(
                DocumentPage(
                    page_number=page_number,
                    content=text
                )
            )

        if not pages:
            raise ValueError(
                "No extractable text found in PDF"
            )

        return pages