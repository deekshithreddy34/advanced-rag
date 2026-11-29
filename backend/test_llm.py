
from app.llm.client import LLMClient


response = LLMClient.generate(
    messages=[
        {
            "role": "system",
            "content": (
                "You are a technical assistant. "
                "Keep answers concise."
            )
        },
        {
            "role": "user",
            "content": (
                "Explain JWT authentication "
                "in two sentences."
            )
        }
    ]
)


print("\nAnswer:", response.content)

print("\nModel:", response.model)

print("Prompt tokens:", response.prompt_tokens)

print(
    "Completion tokens:",
    response.completion_tokens
)

print("Total tokens:", response.total_tokens)

print("Finish reason:", response.finish_reason)