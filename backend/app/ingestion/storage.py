import uuid
from pathlib import Path

from fastapi import UploadFile

from app.core.config import settings


class FileStorage:

    @staticmethod
    def save(
        file: UploadFile,
        knowledge_base_id: uuid.UUID
    ) -> tuple[str, int]:

        original_filename = file.filename or ""

        extension = Path(original_filename).suffix.lower()

        if extension != ".pdf":
            raise ValueError("Only PDF files are supported")

        file.file.seek(0)

        if file.file.read(5) != b"%PDF-":
            raise ValueError("Invalid PDF file")

        file.file.seek(0)

        directory = (
            Path(settings.UPLOAD_DIR)
            / str(knowledge_base_id)
        )

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        unique_filename = f"{uuid.uuid4()}.pdf"

        file_path = directory / unique_filename

        max_size = settings.MAX_FILE_SIZE_MB * 1024 * 1024

        file_size = 0

        try:
            with file_path.open("wb") as destination:

                while True:

                    chunk = file.file.read(1024 * 1024)

                    if not chunk:
                        break

                    file_size += len(chunk)

                    if file_size > max_size:
                        raise ValueError(
                            "File exceeds maximum allowed size"
                        )

                    destination.write(chunk)

        except Exception:
            file_path.unlink(missing_ok=True)
            raise

        return str(file_path), file_size