"""Supabase database client and queries."""

import logging
import time
from dataclasses import dataclass
from functools import wraps
from uuid import UUID

import httpx
from supabase import Client, create_client

from kozzle_tts.config import SupabaseConfig

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_RETRY_BACKOFF_BASE = 1.0  # seconds; delays: 1, 2, 4


def _retry_on_network_error(func):
    """Retry a function up to 3 times on network or HTTP errors.

    Catches httpx transport errors (connection refused, DNS, timeout, etc.)
    and HTTP status errors (5xx, 429, etc.) and retries with exponential
    backoff.  Non-network exceptions propagate immediately.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        last_exc: Exception | None = None
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                return func(*args, **kwargs)
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                if attempt < _MAX_RETRIES:
                    delay = _RETRY_BACKOFF_BASE * (2 ** (attempt - 1))
                    logger.warning(
                        "Network error on attempt %d/%d for %s: %s — retrying in %.1fs",
                        attempt,
                        _MAX_RETRIES,
                        func.__qualname__,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
                else:
                    logger.error(
                        "Network error on attempt %d/%d for %s: %s — giving up",
                        attempt,
                        _MAX_RETRIES,
                        func.__qualname__,
                        exc,
                    )
        raise DatabaseError(
            f"Failed after {_MAX_RETRIES} retries: {last_exc}",
        ) from last_exc

    return wrapper


class KozzleTTSError(Exception):
    """Base exception for kozzle-tts."""

    pass


class DatabaseError(KozzleTTSError):
    """Database-related error."""

    pass


@dataclass
class KorWord:
    """Korean word model."""

    id: int
    public_id: UUID
    lemma: str
    created_at: str
    definition: str | None = None
    pos_id: int | None = None
    level: int | None = None
    pronunciation: str | None = None


@dataclass
class Example:
    """Example sentence model."""

    id: int
    public_id: UUID
    kor_word_id: int
    text: str
    created_at: str
    type: str | None = None
    source: str | None = None


class Database:
    """Supabase database client."""

    def __init__(self, config: SupabaseConfig):
        self._client: Client | None = None
        self._config = config

    @property
    def client(self) -> Client:
        """Get or create Supabase client."""
        if self._client is None:
            self._client = self._create_client()
        return self._client

    @_retry_on_network_error
    def _create_client(self) -> Client:
        """Create Supabase client with retry on network errors."""
        return create_client(self._config.url, self._config.service_role_key)

    @_retry_on_network_error
    def get_kor_words(
        self,
        subset: int | None = None,
        resume_from: int | None = None,
    ) -> list[KorWord]:
        """Fetch Korean words from database.

        Args:
            subset: Maximum number of words to fetch.
            resume_from: Start from words with id >= resume_from.

        Returns:
            List of KorWord objects.
        """
        query = self.client.table("kor_word").select("*").order("id", desc=False)

        if resume_from is not None:
            query = query.gte("id", resume_from)

        if subset is not None:
            query = query.limit(subset)

        response = query.execute()

        if response.data is None:
            return []

        return [
            KorWord(
                id=row["id"],
                public_id=UUID(row["public_id"]),
                lemma=row["lemma"],
                created_at=row["created_at"],
                definition=row.get("definition"),
                pos_id=row.get("pos_id"),
                level=row.get("level"),
                pronunciation=row.get("pronunciation"),
            )
            for row in response.data
        ]

    @_retry_on_network_error
    def get_examples_for_word(self, kor_word_id: int) -> list[Example]:
        """Fetch example sentences for a Korean word.

        Args:
            kor_word_id: The kor_word.id to fetch examples for.

        Returns:
            List of Example objects.
        """
        response = self.client.table("example").select("*").eq("kor_word_id", kor_word_id).execute()

        if response.data is None:
            return []

        return [
            Example(
                id=row["id"],
                public_id=UUID(row["public_id"]),
                kor_word_id=row["kor_word_id"],
                text=row["text"],
                created_at=row["created_at"],
                type=row.get("type"),
                source=row.get("source"),
            )
            for row in response.data
        ]
