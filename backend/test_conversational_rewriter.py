from uuid import uuid4

from app.models.message import (
    Message,
    MessageRole
)

from app.retrieval.conversational import (
    ConversationalQueryRewriter
)


conversation_id = uuid4()


history = [
    Message(
        conversation_id=conversation_id,

        role=MessageRole.USER,

        content="What is JWT authentication?"
    ),

    Message(
        conversation_id=conversation_id,

        role=MessageRole.ASSISTANT,

        content=(
            "JWT authentication uses signed tokens "
            "to verify a user's identity."
        )
    )
]


query = "How long does it remain valid?"


result = ConversationalQueryRewriter.rewrite(
    query=query,

    messages=history
)


print("\nOriginal question:")

print(result.original_query)


print("\nStandalone question:")

print(result.standalone_query)


print("\nRewritten:", result.rewritten)


print(
    "History messages used:",
    result.history_messages_used
)


assert result.original_query == query

assert result.standalone_query.strip()

assert result.history_messages_used == 2

assert result.rewritten

print("\nConversational rewriting test passed.")