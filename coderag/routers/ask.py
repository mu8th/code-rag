"""Ask endpoint: run the full RAG pipeline for a question."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ..services.pipeline import CodeRAG
from ..services.simulate import quote_spans, term_spans

logger = logging.getLogger("code-rag.ask")

router = APIRouter(prefix="/api", tags=["rag"])

#: How many of the best-scoring chunks an explained answer lists (the whole
#: index of a small repository such as this one).
EXPLAIN_LIMIT = 120


class AskRequest(BaseModel):
    """A question to answer against the indexed codebase."""

    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=10)
    #: Also report how the index scored the question and where each source
    #: matched it (offline BM25 index only).
    explain: bool = False


class AskResponse(BaseModel):
    """The grounded answer plus its citations and timing."""

    question: str
    answer: str
    sources: list[dict[str, object]]
    latency_ms: float
    model: str
    engine: str
    confident: bool = True
    best_score: float = 0.0
    #: Present only when the request set ``explain`` and the index is the
    #: offline BM25 one: see :meth:`CodeRAG.explain`.
    relevance: dict[str, object] | None = None


def _explain(rag: CodeRAG, question: str, payload: dict[str, Any]) -> None:
    """Add the index's scores to ``payload`` and mark up each of its sources.

    Every source gains ``marks``, the ``[start, end, term]`` spans of its
    ``text`` where a question word matched (``term`` indexes
    ``relevance["terms"]``; a split identifier is marked whole and by its
    matching parts, as the index counts it), and ``quotes``, the sentences of
    the answer read from it with their place in ``text``. Nothing is added
    when the index cannot explain itself.
    """
    relevance = rag.explain(question, limit=EXPLAIN_LIMIT)
    if relevance is None:
        return
    payload["relevance"] = relevance
    for n, source in enumerate(payload["sources"], start=1):
        text = source["text"]
        source["marks"] = [list(span) for span in term_spans(question, text)]
        source["quotes"] = quote_spans(text, payload["answer"], n)


@router.post("/ask", response_model=AskResponse, response_model_exclude_none=True)
def ask(body: AskRequest, request: Request) -> AskResponse:
    """Answer ``body.question`` using the shared codebase index.

    The :class:`CodeRAG` instance is created once at startup and stored on
    ``app.state`` so the vector index is built a single time and reused.
    """
    rag: CodeRAG = request.app.state.rag
    try:
        result = rag.ask(body.question, k=body.top_k)
    except Exception as exc:  # pragma: no cover - defensive
        # Log the full error server-side; the client gets a stable message
        # that does not leak internal state (paths, model ids, stack text).
        logger.exception("RAG pipeline failed for question %r", body.question)
        raise HTTPException(
            status_code=502,
            detail="The RAG pipeline failed. Check that the local model "
            "endpoints (Ollama and LM Studio) are running.",
        ) from exc
    payload = result.to_dict()
    if body.explain:
        try:
            _explain(rag, body.question, payload)
        except Exception:
            # The explanation is an extra: the answer stands without it.
            logger.exception(
                "Explaining the ranking failed for question %r", body.question
            )
            payload.pop("relevance", None)
            for source in payload["sources"]:
                source.pop("marks", None)
                source.pop("quotes", None)
    return AskResponse(**payload)
