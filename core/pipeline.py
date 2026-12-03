"""RAG pipeline: embed query -> retrieve -> rerank -> generate.

Orchestrates the ``core`` components behind one ``answer()`` call. It depends
only on the ``Embedder``/``Retriever``/``Generator`` interfaces and has no
web-framework dependency, so it can be unit-tested or driven from a script as
easily as from the FastAPI service — and any provider can be swapped underneath
it without this file changing.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from core.llm.base import Generator
from core.llm.prompts import SYSTEM_INSTRUCTION, PromptBuilder
from core.rerank.base import Reranker
from core.retrieval.base import RetrievalResult, Retriever
from shared.config import (
    DEFAULT_RERANK_MIN_SCORE,
    DEFAULT_RERANK_TOP_N,
    DEFAULT_TOP_K,
    MIN_RETRIEVAL_SCORE,
)
from shared.embeddings.base import Embedder

NO_ANSWER = "I don't have that information in my data."


@contextmanager
def _timed(into: dict[str, float], stage: str) -> Iterator[None]:
    """Record how long ``stage`` took, in milliseconds."""
    started = time.perf_counter()
    try:
        yield
    finally:
        into[stage] = round((time.perf_counter() - started) * 1000, 1)


@dataclass
class RAGResult:
    """The answer plus the ordered sources it was grounded in.

    ``sources[i]`` corresponds to citation number ``i + 1`` in the answer text.
    ``retrieved`` counts what the index returned before the relevance floor, so
    callers can tell "nothing matched" apart from "nothing matched well enough".
    ``timings_ms`` breaks the latency down by stage — the only way to know
    whether a slow answer was the embed call, the vector search, or the model.
    """

    answer: str
    sources: list[RetrievalResult] = field(default_factory=list)
    retrieved: int = 0
    timings_ms: dict[str, float] = field(default_factory=dict)
    #: Whether a reranker actually re-ordered these sources. False when none is
    #: configured AND when one is configured but degraded, so a caller logging
    #: this can tell a quietly-degraded answer from a reranked one.
    reranked: bool = False


class RAGPipeline:
    """Wires the query embedder, retriever, and generator into one flow."""

    def __init__(
        self,
        embedder: Embedder,
        retriever: Retriever,
        generator: Generator,
        prompt_builder: PromptBuilder | None = None,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = MIN_RETRIEVAL_SCORE,
        namespaces: Sequence[str | None] = (None,),
        reranker: Reranker | None = None,
        rerank_min_score: float = DEFAULT_RERANK_MIN_SCORE,
        rerank_top_n: int | None = DEFAULT_RERANK_TOP_N,
    ):
        self.embedder = embedder
        self.retriever = retriever
        self.generator = generator
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.top_k = top_k
        self.min_score = min_score
        self.namespaces = tuple(namespaces)
        # NOTE: unlike ``prompt_builder`` just above, where None means "use the
        # default", None here means DISABLED. Reranking is optional and off
        # unless a deployment names a provider.
        self.reranker = reranker
        self.rerank_min_score = rerank_min_score
        self.rerank_top_n = rerank_top_n

    def answer(
        self,
        question: str,
        filters: Mapping[str, Any] | None = None,
        namespace: str | None = None,
    ) -> RAGResult:
        """Embed the question, retrieve context, and generate a cited answer.

        One query reads exactly ONE namespace, so searching several means one
        query each. Each namespace gets its own ``top_k`` rather than sharing
        one: cosine similarity cannot tell a person from a course, and a course
        description — which is *about a topic* — outscores the bio of the person
        who works on that topic. Measured on the golden set, sharing a single
        top_k displaced the first correct chunk on 3 of 10 people questions.
        Per-namespace slots make that arithmetically impossible, and the model
        does the choosing it is already good at.

        ``namespace`` restricts the search to exactly one, overriding the set
        this pipeline was built with. The eval harness uses it to score a case
        against the corpus that owns it.
        """
        timings: dict[str, float] = {}
        targets = (namespace,) if namespace is not None else self.namespaces

        with _timed(timings, "embed"):
            query_embedding = self.embedder.embed_query(question)

        with _timed(timings, "retrieve"):
            results: list[RetrievalResult] = []
            for target in targets:
                results.extend(
                    self.retriever.retrieve(
                        query_embedding, self.top_k, filters=filters, namespace=target
                    )
                )
            # Best-first across the union. Ordering is safe where truncating is
            # not: nothing is dropped, so a strong foreign chunk can only sit
            # above a correct one, never replace it.
            results.sort(key=lambda r: r.score, reverse=True)

        # Vector search always returns top_k rows, however unrelated they are, so
        # without a floor the no-answer path could never fire and the model would
        # be handed junk to cite.
        relevant = [r for r in results if r.score >= self.min_score]
        if not relevant:
            return RAGResult(answer=NO_ANSWER, retrieved=len(results), timings_ms=timings)

        reranked = False
        if self.reranker is not None:
            with _timed(timings, "rerank"):
                relevant = self.reranker.rerank(question, relevant, self.rerank_top_n)
            # A reranker that could not rank -- degraded, out of quota -- hands
            # the list straight back with every rerank_score still None. Keying
            # off the score rather than off "a reranker exists" is what makes
            # the cutoff safe: applied blindly it would compare a threshold
            # against nothing, drop the entire context, and turn every answer
            # into the no-answer string. Losing the reranker must cost
            # relevance, never correctness.
            reranked = any(r.rerank_score is not None for r in relevant)

        if reranked:
            relevant = [
                r
                for r in relevant
                if r.rerank_score is not None and r.rerank_score >= self.rerank_min_score
            ]
            if self.rerank_top_n is not None:
                relevant = relevant[: self.rerank_top_n]
            if not relevant:
                return RAGResult(
                    answer=NO_ANSWER,
                    retrieved=len(results),
                    timings_ms=timings,
                    reranked=True,
                )

        user_message = self.prompt_builder.build_user_message(question, relevant)
        with _timed(timings, "generate"):
            answer = self.generator.generate(SYSTEM_INSTRUCTION, user_message)

        if not answer:
            return RAGResult(
                answer=NO_ANSWER,
                retrieved=len(results),
                timings_ms=timings,
                reranked=reranked,
            )
        return RAGResult(
            answer=answer,
            # Same list, same order, that built the prompt above -- citation [n]
            # is resolved positionally against this, so reordering one without
            # the other silently mis-attributes every citation.
            sources=relevant,
            retrieved=len(results),
            timings_ms=timings,
            reranked=reranked,
        )
