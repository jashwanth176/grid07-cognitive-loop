from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from sklearn.feature_extraction.text import TfidfVectorizer

from grid07.personas import BOT_PERSONAS, BotPersona


class TfidfEmbeddingFunction:
    """A tiny embedding function compatible with Chroma.

    Notes:
    - This is a semantic-ish baseline without requiring external embedding APIs.
    - We fit on the bot persona texts once. Queries are transformed into the same vector space.
    - Chroma expects a dense list[list[float]].

    Chroma v0.5+ expects embedding functions to expose a stable `name()`
    (and optionally `get_config()`) for collection compatibility checks.
    """

    def __init__(self, corpus_texts: list[str]):
        # Char n-grams give a bit of "semantic fuzziness" without external models.
        # It helps match e.g. "OpenAI" with "AI" / "technology" vocab.
        self._vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            lowercase=True,
        )
        self._vectorizer.fit(corpus_texts)

    def __call__(self, input: list[str]) -> list[list[float]]:  # chroma interface
        X = self._vectorizer.transform(input)
        return X.toarray().tolist()

    # --- Chroma EmbeddingFunction compatibility helpers ---
    def embed_documents(self, input) -> list[list[float]]:
        # Some Chroma versions pass list[str]
        if isinstance(input, str):
            input = [input]
        return self.__call__(input)

    def embed_query(self, input) -> list[list[float]]:
        # Some Chroma versions pass str, others list[str]
        if isinstance(input, str):
            input = [input]
        return self.__call__(input)

    def name(self) -> str:
        # Any stable string is fine; used by Chroma to detect embedding mismatches.
        return "grid07_tfidf_v1"

    def get_config(self) -> dict:
        # Minimal config; avoids Chroma warnings and helps future reproducibility.
        return {"type": "tfidf", "stop_words": "english"}


@dataclass
class RouteResult:
    bot: BotPersona
    similarity: float


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def build_persona_vector_store() -> tuple[Collection, TfidfEmbeddingFunction]:
    """Build an in-memory Chroma collection containing the persona vectors."""
    client = chromadb.Client()  # in-memory
    embed_fn = TfidfEmbeddingFunction([b.persona_text for b in BOT_PERSONAS])

    # Provide our embedding function so Chroma can embed on add/query.
    collection = client.get_or_create_collection(
        name="bot_personas",
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

    # Upsert personas
    collection.upsert(
        ids=[b.bot_id for b in BOT_PERSONAS],
        documents=[b.persona_text for b in BOT_PERSONAS],
        metadatas=[{"name": b.name} for b in BOT_PERSONAS],
    )
    return collection, embed_fn


def route_post_to_bots(post_content: str, threshold: float = 0.20, top_k: int | None = 2) -> list[RouteResult]:
    """Route a post to bots based on cosine similarity of persona embeddings.

    The assignment suggests threshold ~0.85 for typical dense embedding models.
    For TF-IDF vectors, similarities are lower, so the default here is lower.

    Args:
        post_content: incoming post text.
        threshold: minimum similarity to consider a bot relevant.
        top_k: optional cap on how many best-matching bots are returned.
    """

    collection, embed_fn = build_persona_vector_store()

    # Query via chroma to get candidate ordering
    res: dict[str, Any] = collection.query(
        query_texts=[post_content],
        n_results=len(BOT_PERSONAS),
        include=["embeddings", "documents", "metadatas", "distances"],
    )

    # Chroma returns distances for the collection space; but to be explicit,
    # we also compute cosine similarity between the raw TF-IDF vectors.
    query_vec = embed_fn([post_content])[0]

    results: list[RouteResult] = []
    ids = res["ids"][0]
    docs = res["documents"][0]

    for bot_id, persona_doc in zip(ids, docs):
        persona_vec = embed_fn([persona_doc])[0]
        sim = _cosine(query_vec, persona_vec)
        bot = next(b for b in BOT_PERSONAS if b.bot_id == bot_id)
        if sim > threshold:
            results.append(RouteResult(bot=bot, similarity=sim))

    # Sort descending similarity
    results.sort(key=lambda r: r.similarity, reverse=True)
    if top_k is not None:
        return results[: max(0, top_k)]
    return results
