import logging

from dataclasses import dataclass

from threading import Lock

import httpx

from app.core.config import settings


logger = logging.getLogger(__name__)


class LLMError(RuntimeError):

    pass


@dataclass
class LLMResponse:

    content: str

    model: str

    prompt_tokens: int

    completion_tokens: int

    total_tokens: int

    finish_reason: str | None


class LLMClient:

    _client: httpx.Client | None = None

    _client_lock = Lock()

    @classmethod
    def get_client(cls) -> httpx.Client:

        with cls._client_lock:

            if (
                cls._client is None
                or cls._client.is_closed
            ):

                cls._client = httpx.Client(
                    timeout=httpx.Timeout(
                        settings.LLM_TIMEOUT_SECONDS,

                        connect=10.0,

                        pool=15.0
                    ),

                    limits=httpx.Limits(
                        max_connections=(
                            settings.LLM_MAX_CONNECTIONS
                        ),

                        max_keepalive_connections=(
                            settings
                            .LLM_MAX_KEEPALIVE_CONNECTIONS
                        ),

                        keepalive_expiry=(
                            settings.LLM_KEEPALIVE_EXPIRY
                        )
                    )
                )

            return cls._client

    @classmethod
    def close(cls) -> None:

        with cls._client_lock:

            if cls._client is not None:

                cls._client.close()

                cls._client = None

    @staticmethod
    def generate(
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None
    ) -> LLMResponse:

        if not settings.OPENROUTER_API_KEY:

            raise LLMError(
                "OpenRouter API key is not configured"
            )

        if not messages:

            raise ValueError(
                "Messages cannot be empty"
            )

        if temperature is None:

            temperature = settings.LLM_TEMPERATURE

        if max_tokens is None:

            max_tokens = settings.LLM_MAX_TOKENS

        headers = {
            "Authorization": (
                f"Bearer {settings.OPENROUTER_API_KEY}"
            ),

            "Content-Type": "application/json"
        }

        payload = {
            "model": settings.LLM_MODEL,

            "messages": messages,

            "temperature": temperature,

            "max_tokens": max_tokens,

            "stream": False
        }

        url = (
            f"{settings.LLM_BASE_URL.rstrip('/')}"
            "/chat/completions"
        )

        try:

            # Reuse the shared HTTP client
            client = LLMClient.get_client()

            response = client.post(
                url,

                headers=headers,

                json=payload
            )

            response.raise_for_status()

        except httpx.TimeoutException as exc:

            raise LLMError(
                "LLM request timed out"
            ) from exc

        except httpx.HTTPStatusError as exc:

            logger.error(
                "LLM provider returned HTTP %s",

                exc.response.status_code
            )

            raise LLMError(
                "LLM provider returned HTTP "
                f"{exc.response.status_code}"
            ) from exc

        except httpx.RequestError as exc:

            raise LLMError(
                "Unable to connect to LLM provider"
            ) from exc

        try:

            data = response.json()

            if data.get("error"):

                raise LLMError(
                    "LLM provider returned an error"
                )

            choice = data["choices"][0]

            content = choice["message"]["content"]

            if not isinstance(content, str):

                raise LLMError(
                    "LLM returned invalid content"
                )

            content = content.strip()

            if not content:

                raise LLMError(
                    "LLM returned an empty response"
                )

            finish_reason = choice.get(
                "finish_reason"
            )

            if finish_reason in {
                "length",
                "error"
            }:

                raise LLMError(
                    "LLM generation did not complete"
                )

            usage = data.get("usage") or {}

            return LLMResponse(
                content=content,

                model=(
                    data.get("model")
                    or settings.LLM_MODEL
                ),

                prompt_tokens=(
                    usage.get("prompt_tokens")
                    or 0
                ),

                completion_tokens=(
                    usage.get("completion_tokens")
                    or 0
                ),

                total_tokens=(
                    usage.get("total_tokens")
                    or 0
                ),

                finish_reason=finish_reason
            )

        except (
            KeyError,
            IndexError,
            TypeError,
            ValueError,
            AttributeError
        ) as exc:

            raise LLMError(
                "Invalid response from LLM provider"
            ) from exc