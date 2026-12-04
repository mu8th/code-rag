"""Tests for the offline simulation engine (no endpoints, no models)."""

from __future__ import annotations

import textwrap
from dataclasses import replace
from pathlib import Path

import numpy as np

from coderag import CodeRAG
from coderag.config import Settings
from coderag.models import Chunk
from coderag.services.simulate import (
    EMBED_DIM,
    LexicalIndex,
    _explanation_spans,
    _explanations,
    _stem,
    _terms,
    _word_stems,
    local_embed,
    quote_spans,
    synthesize_local,
    term_spans,
)


def test_local_embed_is_deterministic() -> None:
    a1 = local_embed(["def foo():\n    return 1"])
    a2 = local_embed(["def foo():\n    return 1"])
    assert a1.shape == (1, EMBED_DIM)
    np.testing.assert_array_equal(a1, a2)


def test_local_embed_normalizes_rows() -> None:
    matrix = local_embed(["alpha beta gamma", "def retrieve_items(query): pass"])
    norms = np.linalg.norm(matrix, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)


def test_local_embed_empty_input() -> None:
    matrix = local_embed([])
    assert matrix.shape == (0, 0)


def test_local_embed_shares_signal_for_similar_text() -> None:
    query = local_embed(["how do I retrieve matching items"])[0]
    related = local_embed(["def retrieve_items(query):\n    return items"])[0]
    unrelated = local_embed(["def paint_house(wall):\n    wall.color = red"])[0]
    assert float(np.dot(query, related)) > float(np.dot(query, unrelated))


def test_synthesize_local_cites_top_chunk() -> None:
    chunks = [
        Chunk("pkg/alpha.py", "retrieve_items", 5, 7, "def retrieve_items(q):\n    return q"),
        Chunk("pkg/beta.py", "helper", 1, 2, "def helper():\n    return 42"),
    ]
    answer = synthesize_local("how do I retrieve items?", chunks)
    assert "`retrieve_items` in pkg/alpha.py (lines 5-7) [1]" in answer
    # No docstring to quote: the signature stands in, and [2] is listed.
    assert "def retrieve_items(q):" in answer
    assert "[2]" in answer


def test_synthesize_local_empty_chunks() -> None:
    assert "No relevant passages" in synthesize_local("q", [])


def _settings(root: Path, tmp: Path) -> Settings:
    return Settings(
        root=root,
        embed_endpoint="http://unused/api/embed",
        embed_model="fake-embed",
        llm_endpoint="http://unused/v1/chat/completions",
        llm_model="fake-llm",
        top_k=2,
        max_tokens=64,
        bind_host="127.0.0.1",
        bind_port=0,
        static_dir=tmp,
    )


def test_pipeline_runs_fully_offline_in_simulate_mode(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "alpha.py").write_text(
        textwrap.dedent(
            """
            def retrieve_items(query):
                return [q for q in QUERIES if query in q]
            """
        ),
        encoding="utf-8",
    )
    (root / "pkg" / "beta.py").write_text(
        textwrap.dedent(
            """
            def paint_house(wall):
                wall.color = red
            """
        ),
        encoding="utf-8",
    )
    # No embedder/synthesizer injected: the defaults must run offline.
    rag = CodeRAG(_settings(root, tmp_path))

    result = rag.ask("How do I retrieve matching items?")

    assert result.model == "simulated"
    assert result.sources, "simulation mode should still retrieve real passages"
    assert result.sources[0].symbol == "retrieve_items"
    assert "retrieve_items" in result.answer
    assert result.latency_ms >= 0


# -- extractive synthesis ------------------------------------------------------

_RANKER = textwrap.dedent(
    '''
    class Ranker:
        """Rank passages by cosine similarity to the query vector.

        The highest score comes first. Ties keep their index order.

        Args:
            k: How many passages to keep, highest score first.
        """
    '''
)


def test_synthesize_local_quotes_matching_docstring_sentences() -> None:
    chunks = [
        Chunk("pkg/rank.py", "Ranker", 1, 9, _RANKER),
        Chunk("pkg/other.py", "helper", 1, 2, "def helper():\n    return 42"),
    ]
    answer = synthesize_local("How are passages ranked by cosine score?", chunks)
    lead = "The closest match is `Ranker` in pkg/rank.py (lines 1-9) [1]."
    assert answer.startswith(lead)
    assert "Rank passages by cosine similarity to the query vector. [1]" in answer
    # The Args: header is dropped and the parameter label stripped.
    assert "Args:" not in answer and "k:" not in answer
    assert "See also [2] `helper` in pkg/other.py" in answer


def test_synthesize_local_skips_incidental_one_word_overlaps() -> None:
    text = '"""Build the cache once. Rank passages by cosine similarity score."""'
    answer = synthesize_local(
        "How does the system build citations for passages?",
        [Chunk("pkg/a.py", "<module>", 1, 1, text)],
    )
    # "Build the cache once." shares only "build" with a 4-term question.
    assert "Build the cache once." not in answer
    assert answer.startswith("The closest match is the `pkg/a.py` module [1].")


def test_stemming_joins_word_forms() -> None:
    assert {_stem(w) for w in ("citations", "citing", "cites")} == {"cit"}
    assert {_stem(w) for w in ("embedding", "embeds", "embedded")} == {"embed"}
    assert _stem("chunks") == _stem("chunk") == "chunk"


# -- BM25 lexical index ----------------------------------------------------------


def _chunks() -> list[Chunk]:
    return [
        Chunk("pkg/rank.py", "Ranker", 1, 9, _RANKER),
        Chunk("pkg/ingest.py", "split_files", 1, 3,
              'def split_files(root):\n    """Split each file into symbol chunks."""'),
        Chunk("pkg/io.py", "save", 1, 2, "def save(path, data):\n    path.write(data)"),
    ]


def test_lexical_index_ranks_the_explaining_passage_first() -> None:
    index = LexicalIndex(_chunks())
    (pos, score), *_ = index.search("how are passages ranked by cosine similarity", 3)
    assert pos == 0
    assert 0.0 < score <= 1.0


def test_lexical_index_scores_unrelated_questions_zero() -> None:
    index = LexicalIndex(_chunks())
    assert index.search("best pizza recipe with mozzarella", 1)[0][1] == 0.0


def test_pipeline_refuses_below_relevance_floor(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "rank.py").write_text(_RANKER, encoding="utf-8")
    settings = replace(_settings(root, tmp_path), min_score=0.2)
    rag = CodeRAG(settings)

    off = rag.ask("What is the capital of France?")
    assert not off.confident and off.sources == []
    assert off.answer.startswith("No confident match in this codebase")
    assert off.model == "simulated"

    on = rag.ask("How are passages ranked by cosine similarity?")
    assert on.confident and on.sources[0].symbol == "Ranker"
    assert on.best_score >= 0.2
    assert "class Ranker" in on.sources[0].text
    assert on.to_dict()["sources"][0]["text"].startswith("class Ranker")


# -- explaining a ranking --------------------------------------------------------


def test_word_stems_keep_the_word_beside_its_stem() -> None:
    text = "VectorIndex ranks the chunks"
    assert _word_stems(text) == [
        ("vector_index", "vector_index"),
        ("vector", "vector"),
        ("index", "index"),
        ("ranks", "rank"),
        ("chunks", "chunk"),
    ]
    assert _terms(text) == [stem for _, stem in _word_stems(text)]


def test_term_spans_mark_the_words_the_index_matched() -> None:
    text = "def embed(texts):\n    # Embeds each text; embedding is cached.\n    ..."
    question = "How are texts embedded, and where is the pizza?"
    spans = term_spans(question, text)
    # Terms are numbered in the order asked: texts=0, embedded=1, pizza=2.
    # The bare name `embed` stems to `emb`, so the index does not count it as
    # "embedded" and it is not marked either.
    assert [(text[a:b], t) for a, b, t in spans] == [
        ("texts", 0), ("Embeds", 1), ("text", 0), ("embedding", 1)
    ]
    assert term_spans("what is this?", text) == []


def test_term_spans_split_identifiers_the_way_the_index_does() -> None:
    text = "index = VectorIndex(rank_passages(x), retrieve_items)"
    spans = term_spans("Which index ranks passages and retrieves items?", text)
    marked = [text[a:b] for a, b, _ in spans]
    # Parts of CamelCase and snake_case names meet the words they contain.
    assert marked == ["index", "Index", "rank", "passages", "items"]
    # A question that names the identifier marks it whole, and its parts too,
    # because the index counts the identifier as all three words.
    whole = term_spans("retrieve_items", text)
    assert [text[a:b] for a, b, _ in whole] == ["retrieve_items", "retrieve", "items"]
    # Every span is read by the index as the stem it is marked with.
    question = "Which index ranks passages and retrieves items?"
    terms = list(dict.fromkeys(_terms(question)))
    for a, b, t in spans:
        assert terms[t] in _terms(text[a:b])


def test_term_spans_count_what_the_index_counts() -> None:
    text = textwrap.dedent(
        '''
        class VectorIndex:
            """Rank passages; base64Encode the __init__ vector_index state."""

            def _stem(self, retrieve_items, HTTPServer):
                # Embeds each vector, then indexes the embedding.
                return VectorIndex(retrieve_items)
        '''
    )
    question = (
        "How does VectorIndex retrieve_items with an index, a vector, base64 "
        "encode, init, stem, embeds and an httpserver?"
    )
    terms = list(dict.fromkeys(_terms(question)))
    counted = _terms(text)
    spans = term_spans(question, text)
    # Every occurrence the index counts for a word of the question is marked,
    # and nothing else is.
    for t, stem in enumerate(terms):
        marked = sum(1 for _, _, term in spans if term == t)
        assert marked == counted.count(stem), stem
    assert all(terms[t] in _terms(text[a:b]) for a, b, t in spans)


_DOCUMENTED = textwrap.dedent(
    '''
    def rank(passages, k):
        """Rank passages by :class:`Score` and keep the
        ``k`` best of them for the answer.

        Args:
            k: How many passages to keep, best first.
        """
        # Ties keep their order in the index, so a
        # ranking never changes between two runs.
        return passages
    '''
)


_TIES = (
    "Ties keep their order in the index, so a ranking never changes between two runs."
)


def test_explanation_spans_locate_each_sentence_in_the_code() -> None:
    found = _explanation_spans(_DOCUMENTED)
    sentences = [sentence for sentence, _, _ in found]
    assert sentences == [
        "Rank passages by `Score` and keep the `k` best of them for the answer.",
        "How many passages to keep, best first.",
        _TIES,
    ]
    assert sentences == _explanations(_DOCUMENTED)
    spans = [_DOCUMENTED[a:b] for _, a, b in found]
    # A sentence's span runs from its first to its last character in the
    # source: across lines, without the parameter label, and with the role
    # and double backticks the sentence itself reads through.
    assert spans[0] == (
        "Rank passages by :class:`Score` and keep the\n    ``k`` best of them "
        "for the answer."
    )
    assert spans[1] == "How many passages to keep, best first."
    assert spans[2] == (
        "Ties keep their order in the index, so a\n    # ranking never changes "
        "between two runs."
    )


def test_explanation_spans_end_a_shortened_sentence_where_it_was_cut() -> None:
    text = '"""Rank ' + "every passage again " * 20 + 'until done."""'
    [(sentence, a, b)] = _explanation_spans(text)
    assert sentence.endswith("…") and len(sentence) <= 221
    assert text[a:b] == sentence[:-1]


def test_quote_spans_find_the_sentences_an_answer_cites() -> None:
    chunks = [Chunk("pkg/rank.py", "rank", 2, 11, _DOCUMENTED)]
    answer = synthesize_local("How are ties in the ranking kept between runs?", chunks)
    quotes = quote_spans(_DOCUMENTED, answer, 1)
    assert [q["text"] for q in quotes] == [_TIES]
    assert f"{_TIES} [1]" in answer
    assert _DOCUMENTED[quotes[0]["start"] : quotes[0]["end"]].startswith("Ties keep")
    # Under another citation number nothing is quoted.
    assert quote_spans(_DOCUMENTED, answer, 2) == []


def test_explain_splits_every_score_by_term() -> None:
    index = LexicalIndex(_chunks())
    question = "how are passages ranked by cosine similarity"
    detail = index.explain(question, 3)

    # The ranking is the one search returns, in the same order.
    ranked = [(row["position"], row["score"]) for row in detail["ranking"]]
    searched = index.search(question, 3)
    assert ranked == [(pos, round(score, 4)) for pos, score in searched]
    # Each score is the sum of what its terms contributed.
    for row in detail["ranking"]:
        assert len(row["parts"]) == len(detail["terms"])
        assert abs(sum(row["parts"]) - row["score"]) < 1e-3
    words = [t["word"] for t in detail["terms"]]
    assert words == ["passages", "ranked", "cosine", "similarity"]
    assert [t["stem"] for t in detail["terms"]][:2] == ["passag", "rank"]
    assert all(t["passages"] == 1 for t in detail["terms"])  # only Ranker has them
    assert abs(sum(t["weight"] for t in detail["terms"]) - 1.0) < 1e-3
    assert detail["matching"] == 1


def test_explain_shows_why_an_off_topic_question_scores_low() -> None:
    index = LexicalIndex(_chunks())
    detail = index.explain("a pizza recipe that ranks", 10)
    by_word = {t["word"]: t for t in detail["terms"]}
    assert list(by_word) == ["pizza", "recipe", "ranks"]
    # Words the code never uses match nothing but still weigh on the ceiling.
    assert by_word["pizza"]["passages"] == 0 and by_word["pizza"]["weight"] > 0
    assert by_word["ranks"]["passages"] == 1
    assert all(row["parts"][0] == 0 for row in detail["ranking"])
    # So the one matching word caps the best score at its own weight.
    best = detail["ranking"][0]
    assert 0 < best["score"] < by_word["ranks"]["weight"] < 0.5
    assert len(detail["ranking"]) == 3  # a limit above the index size lists it all


def test_explain_handles_a_question_with_no_content_words() -> None:
    detail = LexicalIndex(_chunks()).explain("what is this?", 2)
    assert detail["terms"] == [] and detail["matching"] == 0
    assert [row["score"] for row in detail["ranking"]] == [0.0, 0.0]
    assert LexicalIndex(_chunks()).explain("rank", 0)["ranking"] == []


def test_pipeline_explains_its_ranking_in_simulate_mode(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "rank.py").write_text(_RANKER, encoding="utf-8")
    (root / "pkg" / "io.py").write_text(
        "def save(path, data):\n    path.write(data)\n", encoding="utf-8"
    )
    rag = CodeRAG(replace(_settings(root, tmp_path), min_score=0.2))
    question = "How are passages ranked by cosine similarity?"

    detail = rag.explain(question)

    assert detail is not None
    assert detail["floor"] == 0.2 and detail["index_size"] == 2
    top = detail["ranking"][0]
    assert (top["path"], top["symbol"]) == ("pkg/rank.py", "Ranker")
    assert (top["start_line"], top["end_line"]) == (2, 9)
    assert "position" not in top
    # The first rows are exactly the passages the answer cites.
    sources = rag.ask(question).sources
    assert [(s.path, s.symbol) for s in sources] == [
        (row["path"], row["symbol"]) for row in detail["ranking"][: len(sources)]
    ]
    assert top["score"] == round(sources[0].score, 4)
    assert len(rag.explain(question, limit=1)["ranking"]) == 1
