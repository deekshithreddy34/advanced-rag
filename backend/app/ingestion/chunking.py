import re
from dataclasses import dataclass

from app.core.config import settings

from app.ingestion.loaders import DocumentPage


@dataclass
class TextChunk:
    content: str
    chunk_index: int
    page_number: int
    word_count: int


def chunk_fixed(
    text: str,
    chunk_size: int = 200,
    overlap: int = 50
) -> list[str]:

    if chunk_size <= 0:
        raise ValueError(
            "Chunk size must be positive"
        )

    if not 0 <= overlap < chunk_size:
        raise ValueError(
            "Overlap must be smaller than chunk size"
        )

    words = text.split()

    chunks = []

    step = chunk_size - overlap

    for i in range(0, len(words), step):

        chunk = " ".join(
            words[i:i + chunk_size]
        )

        if chunk.strip():
            chunks.append(chunk)

        if i + chunk_size >= len(words):
            break

    return chunks


def chunk_recursive(
    text: str,
    max_size: int = 200
) -> list[str]:

    if max_size <= 0:
        raise ValueError(
            "Maximum chunk size must be positive"
        )

    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]

    chunks = []

    for paragraph in paragraphs:

        words = paragraph.split()

        if len(words) <= max_size:

            chunks.append(paragraph)

        else:

            sentences = re.split(
                r"(?<=[.!?])\s+",
                paragraph
            )

            current = []
            current_length = 0

            for sentence in sentences:

                sentence_length = len(
                    sentence.split()
                )

                if sentence_length > max_size:

                    if current:
                        chunks.append(" ".join(current))
                        current = []
                        current_length = 0

                    chunks.extend(
                        chunk_fixed(
                            sentence,
                            chunk_size=max_size,
                            overlap=0
                        )
                    )

                    continue

                if (
                    current_length + sentence_length
                    > max_size
                    and current
                ):

                    chunks.append(" ".join(current))

                    current = []
                    current_length = 0

                current.append(sentence)

                current_length += sentence_length

            if current:
                chunks.append(" ".join(current))

    return chunks


class ChunkingEngine:

    @staticmethod
    def process(
        pages: list[DocumentPage],
        strategy: str = "recursive"
    ) -> list[TextChunk]:

        if strategy not in {"fixed", "recursive"}:
            raise ValueError(
                f"Unsupported chunking strategy: {strategy}"
            )

        results = []

        chunk_index = 0

        for page in pages:

            if strategy == "fixed":

                chunks = chunk_fixed(
                    text=page.content,
                    chunk_size=settings.CHUNK_SIZE,
                    overlap=settings.CHUNK_OVERLAP
                )

            else:

                chunks = chunk_recursive(
                    text=page.content,
                    max_size=settings.CHUNK_SIZE
                )

            for chunk in chunks:

                results.append(
                    TextChunk(
                        content=chunk,
                        chunk_index=chunk_index,
                        page_number=page.page_number,
                        word_count=len(chunk.split())
                    )
                )

                chunk_index += 1

        return results