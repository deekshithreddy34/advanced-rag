from app.ingestion.loaders import PDFLoader
from app.ingestion.chunking import ChunkingEngine


file_path = input("Enter PDF file path: ")


pages = PDFLoader.load(file_path)

print(f"\nExtracted pages: {len(pages)}")


for page in pages:

    print(f"\nPage: {page.page_number}")
    print(f"Words: {len(page.content.split())}")
    print(page.content[:200])


for strategy in ["fixed", "recursive"]:

    chunks = ChunkingEngine.process(
        pages=pages,
        strategy=strategy
    )

    print(f"\nStrategy: {strategy}")
    print(f"Total chunks: {len(chunks)}")

    for chunk in chunks[:5]:

        print("\n" + "=" * 50)

        print(f"Chunk index: {chunk.chunk_index}")
        print(f"Page number: {chunk.page_number}")
        print(f"Word count: {chunk.word_count}")
        print(f"Content: {chunk.content[:200]}")