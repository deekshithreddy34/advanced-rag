from app.ingestion.loaders import DocumentPage

from app.ingestion.chunking import TextChunk

from app.ingestion.contextualizer import Contextualizer


pages = [
    DocumentPage(
        page_number=1,

        content=(
            "Engineering Performance Report 2025. "
            "The company migrated its infrastructure "
            "to AWS in January 2025."
        )
    ),

    DocumentPage(
        page_number=2,

        content=(
            "The migration reduced response "
            "times by 40%."
        )
    ),

    DocumentPage(
        page_number=3,

        content=(
            "This resulted in annual savings "
            "of $250,000."
        )
    )
]


chunk = TextChunk(
    content=(
        "This resulted in annual savings "
        "of $250,000."
    ),

    chunk_index=2,

    page_number=3,

    word_count=8
)


result = Contextualizer.enrich(
    pages=pages,

    chunk=chunk,

    filename="engineering-report.pdf"
)


print("\nOriginal content:")

print(result.original_content)


print("\nGenerated prefix:")

print(result.context_prefix)


print("\nContextualized content:")

print(result.contextual_content)


print("\nSuccessfully enriched:")

print(result.enriched)


assert result.original_content == chunk.content

assert result.contextual_content.endswith(
    chunk.content
)


print("\nContent preservation assertions passed.")