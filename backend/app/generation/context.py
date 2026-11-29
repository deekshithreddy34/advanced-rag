from dataclasses import dataclass

from app.core.config import settings

from app.retrieval.semantic import RetrievalResult


@dataclass
class ContextSource:

    source_id: str
    result: RetrievalResult


@dataclass
class ContextBundle:

    context: str

    sources: list[ContextSource]


class ContextBuilder:

    @staticmethod
    def build(
        results: list[RetrievalResult],
        max_characters: int | None = None
    ) -> ContextBundle:

        if max_characters is None:

            max_characters = (
                settings.MAX_CONTEXT_CHARACTERS
            )

        if max_characters <= 0:

            raise ValueError(
                "Context limit must be positive"
            )

        context_blocks = []

        sources = []

        seen_ids = set()

        current_length = 0

        separator = "\n\n---\n\n"

        for result in results:

            # Skip duplicate chunks
            if result.chunk_id in seen_ids:

                continue

            if not result.content.strip():

                continue

            # Generate source identifier
            source_id = f"S{len(sources) + 1}"

            page_number = (
                result.page_number
                if result.page_number is not None
                else "Unknown"
            )

            # Construct context block
            block = (
                f"[{source_id}]\n"

                f"Filename: {result.filename}\n"

                f"Page: {page_number}\n"

                f"Content:\n{result.content}"
            )

            additional_length = len(block)

            if context_blocks:

                additional_length += len(separator)

            # Enforce context size limit
            if (
                current_length + additional_length
                > max_characters
            ):

                continue

            context_blocks.append(block)

            sources.append(
                ContextSource(
                    source_id=source_id,
                    result=result
                )
            )

            seen_ids.add(result.chunk_id)

            current_length += additional_length

        context = separator.join(
            context_blocks
        )

        return ContextBundle(
            context=context,
            sources=sources
        )