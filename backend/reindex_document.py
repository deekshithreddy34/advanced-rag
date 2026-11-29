from uuid import UUID

from app.db.session import SessionLocal

from app.ingestion.pipeline import IngestionPipeline


document_id = UUID(
    input("Enter document ID: ").strip()
)


with SessionLocal() as db:

    document = IngestionPipeline.process(
        db=db,

        document_id=document_id,

        strategy="recursive",

        force_reindex=True
    )

    print("\nDocument reindexed successfully")

    print("Filename:", document.filename)

    print("Status:", document.status.value)

    print("Total chunks:", document.total_chunks)