from collections import OrderedDict

from dataclasses import dataclass

from threading import RLock

from typing import Callable

from uuid import UUID

from rank_bm25 import BM25Okapi

from app.core.config import settings


@dataclass
class BM25Entry:

    chunk_id: UUID

    document_id: UUID

    filename: str

    content: str

    page_number: int | None

    chunk_index: int

    contextualized: bool

    metadata: dict


@dataclass
class BM25Index:

    signature: tuple

    entries: list[BM25Entry]

    tokenized_corpus: list[list[str]]

    index: BM25Okapi | None


class BM25Cache:

    def __init__(self, max_entries: int):

        if max_entries <= 0:

            raise ValueError(
                "Cache capacity must be positive"
            )

        self.max_entries = max_entries

        self._cache = OrderedDict()

        self._lock = RLock()

        self._hits = 0

        self._misses = 0

        self._evictions = 0

        self._invalidations = 0

    def get_or_build(
        self,
        knowledge_base_id: UUID,
        signature: tuple,
        builder: Callable[[], BM25Index]
    ) -> BM25Index:

        with self._lock:

            existing = self._cache.get(
                knowledge_base_id
            )

            # Cache hit
            if (
                existing is not None
                and existing.signature == signature
            ):

                self._hits += 1

                self._cache.move_to_end(
                    knowledge_base_id
                )

                return existing

            # Cache miss
            self._misses += 1

            if existing is not None:

                self._cache.pop(
                    knowledge_base_id
                )

                self._invalidations += 1

            # Construct the BM25 index
            index = builder()

            self._cache[knowledge_base_id] = index

            self._cache.move_to_end(
                knowledge_base_id
            )

            # Enforce maximum cache capacity
            while (
                len(self._cache)
                > self.max_entries
            ):

                self._cache.popitem(
                    last=False
                )

                self._evictions += 1

            return index

    def invalidate(
        self,
        knowledge_base_id: UUID
    ) -> None:

        with self._lock:

            removed = self._cache.pop(
                knowledge_base_id,
                None
            )

            if removed is not None:

                self._invalidations += 1

    def clear(self) -> None:

        with self._lock:

            self._cache.clear()

            self._hits = 0

            self._misses = 0

            self._evictions = 0

            self._invalidations = 0

    def stats(self) -> dict:

        with self._lock:

            total_requests = (
                self._hits + self._misses
            )

            return {
                "size": len(self._cache),

                "max_entries": self.max_entries,

                "hits": self._hits,

                "misses": self._misses,

                "evictions": self._evictions,

                "invalidations": self._invalidations,

                "hit_rate": (
                    round(
                        self._hits / total_requests,
                        4
                    )
                    if total_requests
                    else 0.0
                )
            }


bm25_cache = BM25Cache(
    max_entries=settings.BM25_CACHE_MAX_ENTRIES
)