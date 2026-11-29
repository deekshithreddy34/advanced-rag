import json

from pathlib import Path

from uuid import UUID

from pydantic import (
    BaseModel,
    Field,
    model_validator,
    field_validator
)


def build_page_id(
    document_id: UUID,
    page_number: int
) -> str:

    return f"{document_id}:{page_number}"


class RelevantPage(BaseModel):

    document_id: UUID

    page_number: int = Field(
        ge=1
    )

    relevance: int = Field(
        default=3,
        ge=1,
        le=3
    )

    @property
    def page_id(self) -> str:

        return build_page_id(
            self.document_id,

            self.page_number
        )


class EvaluationQuestion(BaseModel):

    id: str = Field(
        min_length=1,
        max_length=100
    )

    question: str = Field(
        min_length=1,
        max_length=2000
    )

    expected_answer: str | None = None

    category: str = "general"

    relevant_pages: list[RelevantPage] = Field(
        min_length=1
    )

    @field_validator("question")
    @classmethod
    def validate_question(
        cls,
        value: str
    ) -> str:

        value = value.strip()

        if not value:

            raise ValueError(
                "Question cannot be empty"
            )

        return value

    @model_validator(mode="after")
    def validate_relevance_labels(self):

        page_ids = [
            page.page_id

            for page in self.relevant_pages
        ]

        if len(page_ids) != len(set(page_ids)):

            raise ValueError(
                "Duplicate relevant page labels"
            )

        return self

    def get_relevance_labels(
        self
    ) -> dict[str, int]:

        return {
            page.page_id: page.relevance

            for page in self.relevant_pages
        }


class EvaluationDataset(BaseModel):

    name: str = Field(
        min_length=1,
        max_length=255
    )

    description: str = ""

    questions: list[EvaluationQuestion] = Field(
        min_length=1,
        max_length=100
    )

    @model_validator(mode="after")
    def validate_unique_questions(self):

        question_ids = [
            question.id

            for question in self.questions
        ]

        if len(question_ids) != len(set(question_ids)):

            raise ValueError(
                "Duplicate evaluation question IDs"
            )

        return self

    @classmethod
    def load(
        cls,
        file_path: str
    ) -> "EvaluationDataset":

        path = Path(file_path)

        if not path.is_file():

            raise ValueError(
                "Evaluation dataset file not found"
            )

        with path.open(
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        return cls.model_validate(data)