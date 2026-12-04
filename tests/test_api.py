"""Tests for the FastAPI demo server endpoints (no live model required)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from fastapi.testclient import TestClient

from coderag import CodeRAG
from coderag.config import Settings
from coderag.main import app
from coderag.models import Chunk


class FakeEmbedder:
    def __init__(self) -> None:
        self.dim = 2

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            out[i][0 if "retrieve_items" in t else 1] = 1.0
        return out


def _fake_synthesizer(question: str, chunks: Sequence[Chunk]) -> str:
    return "ok:" + ",".join(c.symbol for c in chunks)


def _build_client(tmp_path) -> TestClient:
    settings = Settings(
        root=tmp_path,
        embed_endpoint="http://unused",
        embed_model="fake",
        llm_endpoint="http://unused",
        llm_model="fake-llm",
        top_k=3,
        max_tokens=32,
        bind_host="127.0.0.1",
        bind_port=0,
        static_dir=tmp_path,
    )
    # Bypass the startup event: attach the shared RAG instance directly.
    app.state.rag = CodeRAG(
        settings, embedder=FakeEmbedder(), synthesizer=_fake_synthesizer
    )
    return TestClient(app)


def test_status_reports_ok(tmp_path) -> None:
    client = _build_client(tmp_path)
    r = client.get("/api/status")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["llm_model"] == "fake-llm"
    assert "index_size" in data


def test_ask_returns_answer_and_sources(tmp_path) -> None:
    # seed a tiny repo so retrieval finds the right symbol
    (tmp_path / "m.py").write_text(
        "def retrieve_items(query):\n    return []\n", encoding="utf-8"
    )
    client = _build_client(tmp_path)
    r = client.post("/api/ask", json={"question": "How do I retrieve matching items?"})
    assert r.status_code == 200
    data = r.json()
    assert data["answer"].startswith("ok:")
    assert isinstance(data["sources"], list)
    assert data["sources"][0]["symbol"] == "retrieve_items"
    assert "latency_ms" in data


def test_ask_rejects_empty_question(tmp_path) -> None:
    client = _build_client(tmp_path)
    r = client.post("/api/ask", json={"question": ""})
    assert r.status_code == 422


def _simulated_client(tmp_path) -> TestClient:
    """A client whose pipeline runs the offline BM25 engine (no fakes)."""
    (tmp_path / "m.py").write_text(
        'def retrieve_items(query):\n    """Retrieve the items that match.\n\n'
        '    Matching items are retrieved in index order."""\n'
        "    return []\n\n\ndef paint_house(wall):\n    wall.color = 1\n",
        encoding="utf-8",
    )
    settings = Settings(
        root=tmp_path,
        embed_endpoint="http://unused",
        embed_model="fake",
        llm_endpoint="http://unused",
        llm_model="fake-llm",
        top_k=2,
        max_tokens=32,
        bind_host="127.0.0.1",
        bind_port=0,
        static_dir=tmp_path,
        min_score=0.2,
    )
    app.state.rag = CodeRAG(settings)
    return TestClient(app)


def test_ask_explains_the_ranking_on_request(tmp_path) -> None:
    client = _simulated_client(tmp_path)
    question = "How do I retrieve matching items?"

    plain = client.post("/api/ask", json={"question": question}).json()
    # Without the flag the response is what it always was.
    assert "relevance" not in plain
    assert all("marks" not in s and "quotes" not in s for s in plain["sources"])

    data = client.post("/api/ask", json={"question": question, "explain": True}).json()
    relevance = data["relevance"]
    assert relevance["floor"] == 0.2 and relevance["index_size"] == 2
    assert [t["word"] for t in relevance["terms"]] == ["retrieve", "matching", "items"]
    ranking = relevance["ranking"]
    assert [row["symbol"] for row in ranking] == ["retrieve_items", "paint_house"]
    assert ranking[0]["score"] == data["best_score"] == data["sources"][0]["score"]
    assert ranking[1]["score"] == 0 and relevance["matching"] == 1
    assert data["answer"] == plain["answer"]

    # Each source marks where the question's words occur in its text...
    top = data["sources"][0]
    marked = [(top["text"][a:b], term) for a, b, term in top["marks"]]
    assert marked[:2] == [("retrieve", 0), ("items", 2)]  # parts of retrieve_items
    assert ("Retrieve", 0) in marked and ("Matching", 1) in marked
    # The crude stemmer keeps "retrieved" apart from "retrieve", and so do marks.
    assert all(word != "retrieved" for word, _ in marked)
    # ...and where each sentence the answer quotes from it was read.
    assert [q["text"] for q in top["quotes"]] == [
        "Retrieve the items that match.",
        "Matching items are retrieved in index order.",
    ]
    for quote in top["quotes"]:
        assert top["text"][quote["start"] : quote["end"]] == quote["text"]
        assert f"{quote['text']} [1]" in data["answer"]


def test_explain_is_left_out_when_the_index_cannot_explain(tmp_path) -> None:
    # A vector index has no per-word scores, and a refusal cites no sources.
    vector = _build_client(tmp_path)
    r = vector.post("/api/ask", json={"question": "anything", "explain": True})
    assert r.status_code == 200 and "relevance" not in r.json()

    simulated = _simulated_client(tmp_path)
    off = simulated.post(
        "/api/ask", json={"question": "best pizza recipe", "explain": True}
    ).json()
    assert off["confident"] is False and off["sources"] == []
    assert off["relevance"]["matching"] == 0
    assert [t["passages"] for t in off["relevance"]["terms"]] == [0, 0, 0]


def test_a_failing_explanation_still_returns_the_answer(
    tmp_path, monkeypatch
) -> None:
    client = _simulated_client(tmp_path)
    question = "How do I retrieve matching items?"
    plain = client.post("/api/ask", json={"question": question}).json()

    def broken(*args, **kwargs):
        raise RuntimeError("explain failed")

    monkeypatch.setattr(CodeRAG, "explain", broken)
    r = client.post("/api/ask", json={"question": question, "explain": True})
    assert r.status_code == 200
    data = r.json()
    # The answer is exactly the unexplained one: no partial explanation leaks out.
    assert data["answer"] == plain["answer"] and "relevance" not in data
    assert data["sources"] == plain["sources"]
