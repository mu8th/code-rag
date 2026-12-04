"""Offline simulation engine: real retrieval, extractive synthesis, no models.

The demo is meant to run 24/7 on a machine that does not keep a local LLM
loaded, so this module provides a fully offline path through the pipeline:

- :class:`LexicalIndex` ranks passages with BM25 over three weighted fields:
  the file path and symbol name, the docstring and comment prose, and every
  code term. Scores are normalized to the share of the question matched, from
  0 to 1, which gives the pipeline's relevance floor a stable meaning across
  questions.

- :func:`synthesize_local` replaces the LLM step with extractive synthesis: it
  quotes the docstring and comment sentences from the retrieved passages that
  share the most rare terms with the question, and cites each one. Every
  sentence in the answer is copied from the code it cites, so the answer is
  exactly as good as the retrieval, never better.

- :func:`local_embed` is a deterministic feature-hashing vectorizer (the
  "hashing trick") for callers that need offline vectors in the embedding
  contract: the same text always yields the same L2-normalized vector, with no
  network and no model weights.

Everything here is standard library plus numpy; nothing in this module touches
the network.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any

import numpy as np

from ..models import Chunk

#: Dimensionality of the simulated embedding space.
EMBED_DIM = 512

#: Token pattern: runs of lowercase letters, digits, and underscores, so Python
#: identifiers like ``cosine_similarity`` stay intact as single tokens.
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


#: English function words and Python boilerplate. They appear in nearly every
#: question and every chunk, so they carry no signal about *which* code is
#: relevant and only dilute the ranking score.
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can",
        "could", "did", "do", "does", "doing", "for", "from", "had", "has", "have",
        "how", "i", "if", "in", "into", "is", "it", "its", "may", "me", "my", "not",
        "of", "on", "or", "our", "should", "so", "than", "that", "the", "their",
        "them", "then", "there", "these", "they", "this", "those", "to", "us",
        "was", "we", "were", "what", "when", "where", "which", "while", "who",
        "why", "will", "with", "would", "you", "your",
        # Python boilerplate
        "def", "class", "self", "cls", "return", "none", "true", "false",
        "import", "pass", "elif", "else", "str", "int", "float", "bool", "list",
        "dict", "tuple", "set", "any",
    }
)

_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")


_SUFFIXES = ("ations", "ation", "ions", "ion", "ing", "ies", "es", "ed", "s")


def _stem(token: str) -> str:
    """Strip a common English suffix so ``chunks``/``chunking``/``chunk`` meet.

    Deliberately crude (no dictionary): it only needs to be consistent, because
    queries and passages go through the same function. ``citations``,
    ``citing`` and ``cites`` all become ``cit``; ``embedding`` and ``embeds``
    become ``embed``.
    """
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            stem = token[: -len(suffix)]
            if suffix == "ies":
                return stem + "y"
            if len(stem) > 3 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
                stem = stem[:-1]  # embedd -> embed
            return stem
    return token


def _content_stem(word: str) -> str | None:
    """The stem of a lowercased ``word``, or None for a word that carries no signal."""
    if word in STOPWORDS or len(word) < 2 or word.isdigit():
        return None
    return _stem(word)


def _word_stems(text: str) -> list[tuple[str, str]]:
    """Content words of ``text`` in order, each paired with its stem.

    Words are lowercased and stopword-free. ``VectorIndex`` and
    ``retrieve_items`` are split into their parts as well as kept whole
    (``vector_index``, ``vector``, ``index``), so a natural-language query can
    meet a code identifier.
    """
    spaced = _CAMEL_RE.sub(r"\1_\2", text)
    pairs: list[tuple[str, str]] = []
    for tok in _TOKEN_RE.findall(spaced.lower()):
        parts = [p for p in tok.split("_") if p] if "_" in tok else []
        for word in [tok, *parts]:
            stem = _content_stem(word)
            if stem is not None:
                pairs.append((word, stem))
    return pairs


def _terms(text: str) -> list[str]:
    """Content terms of ``text``: lowercased, split, stopword-free, stemmed."""
    return [stem for _, stem in _word_stems(text)]


def _query_stems(question: str) -> list[str]:
    """The distinct content terms of ``question``, in the order asked."""
    return list(dict.fromkeys(_terms(question)))


#: An identifier as written, before :data:`_CAMEL_RE` and lowercasing.
_IDENT_RE = re.compile(r"[A-Za-z0-9_]+")
_LOWER_OR_DIGIT = frozenset("abcdefghijklmnopqrstuvwxyz0123456789")
_UPPER = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def _identifier_parts(token: str) -> list[tuple[int, int]]:
    """Where :func:`_word_stems` divides ``token``, as ``(start, end)`` offsets.

    Underscores and lower-to-upper case changes separate the parts
    (``retrieve_items``, ``VectorIndex``). Returns ``[]`` for a token with
    neither, which is then only ever matched whole.
    """
    parts: list[tuple[int, int]] = []
    start = 0
    divided = False
    for j, char in enumerate(token):
        if char == "_":
            divided = True
            if j > start:
                parts.append((start, j))
            start = j + 1
        elif j and token[j - 1] in _LOWER_OR_DIGIT and char in _UPPER:
            divided = True
            parts.append((start, j))
            start = j
    if not divided:
        return []
    if len(token) > start:
        parts.append((start, len(token)))
    return parts


def term_spans(question: str, text: str) -> list[tuple[int, int, int]]:
    """Locate the words of ``text`` that the lexical index matches to ``question``.

    The text is tokenized exactly as the index tokenizes it, so a UI can mark
    these spans instead of re-implementing the stemmer: ``embeds`` and
    ``embedding`` both meet ``embed``, and ``Index`` inside ``VectorIndex``
    meets ``index``.

    Args:
        question: The user's question.
        text: The code to mark up.

    Returns:
        ``(start, end, term)`` character spans in order of ``start``, where
        ``term`` is the position of the matched word among the question's
        distinct content words (the order of :meth:`LexicalIndex.explain`'s
        ``terms``). The index counts a split identifier as a whole and as each
        of its parts, so a span for the whole identifier is followed by spans
        for the parts inside it that match as well.
    """
    wanted = {stem: i for i, stem in enumerate(_query_stems(question))}
    spans: list[tuple[int, int, int]] = []
    if not wanted:
        return spans
    for match in _IDENT_RE.finditer(text):
        token = match.group()
        whole = _content_stem(_CAMEL_RE.sub(r"\1_\2", token).lower())
        if whole is not None and whole in wanted:
            spans.append((match.start(), match.end(), wanted[whole]))
        for a, b in _identifier_parts(token):
            stem = _content_stem(token[a:b].lower())
            if stem is not None and stem in wanted:
                spans.append((match.start() + a, match.start() + b, wanted[stem]))
    return spans


#: Bigrams add phrase signal ("vector index") but are noisier than single
#: terms, so they count at a fraction of a term's weight.
_BIGRAM_WEIGHT = 0.5


def _tokenize(text: str) -> list[str]:
    """Content terms plus adjacent-term bigrams (phrase signal)."""
    tokens = _terms(text)
    bigrams = [f"{a}_{b}" for a, b in pairwise(tokens)]
    return tokens + bigrams


def _bucket(token: str) -> tuple[int, float]:
    """Map a token to (bucket index, sign) using a stable hash.

    Python's built-in ``hash`` is salted per process for strings, so it would
    make embeddings non-reproducible across runs; hashlib is stable.
    """
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    index = int.from_bytes(digest[:4], "big") % EMBED_DIM
    sign = 1.0 if digest[4] % 2 == 0 else -1.0
    return index, sign


def local_embed(texts: Sequence[str]) -> np.ndarray:
    """Deterministically embed ``texts`` offline (no endpoint, no model).

    Args:
        texts: Strings to embed (may be empty).

    Returns:
        A numpy matrix of shape ``(len(texts), EMBED_DIM)`` with L2-normalized
        rows. An empty input returns an empty ``(0, 0)`` array so callers can
        branch on shape, matching the Ollama embedder's contract.
    """
    return _hash_vectors(texts, None)


def _hash_vectors(
    texts: Sequence[str], idf: Mapping[str, float] | None
) -> np.ndarray:
    """Feature-hash ``texts`` with sublinear term frequency and optional weights."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    matrix = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
    for i, text in enumerate(texts):
        for token, count in Counter(_tokenize(text)).items():
            weight = 1.0 + math.log(count)
            if "_" in token:
                weight *= _BIGRAM_WEIGHT
            if idf is not None:
                weight *= idf.get(token, idf.get("", 1.0))
            index, sign = _bucket(token)
            matrix[i, index] += sign * weight
        norm = np.linalg.norm(matrix[i])
        if norm > 0:
            matrix[i] /= norm
    return matrix


class LexicalIndex:
    """BM25 index over a chunk's identifiers, docstrings and comments.

    Natural-language questions meet code mostly through names and prose, so
    each passage is indexed as three weighted fields: its location (file path
    and symbol name, x3), its docstring and comment text (x2), and every term
    in the code (x1). Scores are BM25 divided by the best score the question
    could reach, so they read as "share of the question matched" (0 to 1) and a
    fixed relevance floor means the same thing for every question.

    Args:
        chunks: The passages to index.
        k1: BM25 term-frequency saturation.
        b: BM25 length normalization.
    """

    def __init__(
        self, chunks: Sequence[Chunk], k1: float = 1.2, b: float = 0.75
    ) -> None:
        self._k1 = k1
        self._b = b
        self._docs: list[Counter[str]] = []
        for chunk in chunks:
            location = f"{chunk.path.rsplit('.', 1)[0]} {chunk.symbol}"
            prose = " ".join(_explanation_text(chunk.text))
            terms = _terms(location) * 3 + _terms(prose) * 2 + _terms(chunk.text)
            self._docs.append(Counter(terms))
        lengths = [sum(d.values()) for d in self._docs]
        self._lengths = np.array(lengths, dtype=np.float64)
        self._avg_len = float(self._lengths.mean()) if len(self._docs) else 0.0
        doc_freq: Counter[str] = Counter()
        for doc in self._docs:
            doc_freq.update(doc.keys())
        n = len(self._docs)
        #: Inverse document frequency per term (BM25+ style, never negative).
        self.idf: dict[str, float] = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

    @property
    def size(self) -> int:
        """Number of indexed passages."""
        return len(self._docs)

    def _weight(self, term: str) -> float:
        """Weight of ``term`` in the score ceiling.

        A term the code never uses still counts (at the rarest-term weight),
        so an off-topic question that happens to share one common word with
        the code cannot score as a full match.
        """
        unseen = math.log(1 + (len(self._docs) + 0.5) / 0.5)
        return self.idf.get(term, unseen)

    def _score(self, question: str) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Score every passage for ``question``.

        Returns:
            The question's distinct stems, the score of each passage, and a
            ``(stems, passages)`` matrix holding the part of each score that
            each stem contributed.
        """
        query = _query_stems(question)
        scores = np.zeros(len(self._docs), dtype=np.float64)
        parts = np.zeros((len(query), len(self._docs)), dtype=np.float64)
        ceiling = sum(self._weight(t) for t in query) * (self._k1 + 1)
        if ceiling and self._docs:
            norm = self._k1 * (1 - self._b + self._b * self._lengths / self._avg_len)
            for row, term in enumerate(query):
                if term not in self.idf:
                    continue
                counts = [doc.get(term, 0) for doc in self._docs]
                tf = np.array(counts, dtype=np.float64)
                parts[row] = self.idf[term] * tf * (self._k1 + 1) / (tf + norm)
                scores += parts[row]
            scores /= ceiling
            parts /= ceiling
        return query, scores, parts

    def search(self, question: str, k: int) -> list[tuple[int, float]]:
        """Return the top-``k`` ``(position, score)`` pairs for ``question``.

        Scores are in ``[0, 1]``: 1 means every question term matched about as
        strongly as BM25 allows; 0 means no question term occurs in the code.
        """
        if not self._docs or k <= 0:
            return []
        _, scores, _ = self._score(question)
        k = min(k, len(scores))
        top = np.argsort(-scores, kind="stable")[:k]
        return [(int(pos), float(scores[pos])) for pos in top]

    def explain(self, question: str, limit: int) -> dict[str, Any]:
        """Report how ``question`` scored, term by term and passage by passage.

        Args:
            question: The user's question.
            limit: How many of the best passages to list.

        Returns:
            A JSON-ready dict. ``terms`` lists the question's content words in
            order: the ``word`` as asked, its ``stem``, the number of
            ``passages`` that contain it, and its ``weight``, the share of a
            perfect score it carries (rarer words weigh more). ``ranking``
            lists the best ``limit`` passages, best first: each ``position``
            in the index, its ``score``, and the ``parts`` of that score in
            ``terms`` order. ``matching`` counts the passages that share at
            least one term with the question.
        """
        query, scores, parts = self._score(question)
        asked: dict[str, str] = {}
        for word, stem in _word_stems(question):
            asked.setdefault(stem, word)
        total = sum(self._weight(t) for t in query)
        terms = [
            {
                "word": asked[stem],
                "stem": stem,
                "passages": int(np.count_nonzero(parts[row])),
                "weight": round(self._weight(stem) / total, 4),
            }
            for row, stem in enumerate(query)
        ]
        top = np.argsort(-scores, kind="stable")[: max(0, limit)]
        ranking = [
            {
                "position": int(pos),
                "score": round(float(scores[pos]), 4),
                "parts": [round(float(part), 4) for part in parts[:, pos]],
            }
            for pos in top
        ]
        return {
            "terms": terms,
            "ranking": ranking,
            "matching": int(np.count_nonzero(scores)),
        }


_LABEL_RE = re.compile(r"^[A-Za-z_]+:$")


def _citation_line(text: str) -> str:
    """Pick the line that best represents a chunk for display.

    Prefers the symbol's signature (``def``/``class`` line); falls back to the
    first line that is not blank, a comment, a docstring delimiter, or a bare
    docstring label such as ``Args:``.
    """
    fallback = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(("def ", "class ")):
            if len(line) > 100:
                return line[:100].rstrip() + "…"
            return line
        if line.startswith(("@", '"""', "'''")) or _LABEL_RE.match(line):
            continue
        if not fallback:
            fallback = line[:100].rstrip() + ("…" if len(line) > 100 else "")
    return fallback


_DOCSTRING_RE = re.compile(r'("""|\'\'\')(.*?)\1', re.DOTALL)
_SECTION_RE = re.compile(
    r"^(Args|Arguments|Returns|Yields|Raises|Attributes|Example|Examples|Note|Notes):$"
)
_BULLET_RE = re.compile(r"^(?:[-*+]|\d+\.)\s+")
_PARAM_RE = re.compile(r"^\*{0,2}\w+(\s*\([^)]*\))?:\s+")
#: Sphinx cross-reference roles (:class:`Source`) read as plain code spans.
_ROLE_RE = re.compile(r":(?:class|func|meth|mod|attr|data|exc):(`[^`]+`)")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z`(])")

#: Bounds that keep a simulated answer readable.
_MAX_SENTENCES = 3
_MAX_PER_CHUNK = 2
_MAX_SENTENCE_CHARS = 220
#: A sentence must score at least this share of the best sentence to be quoted,
#: so a weak one-word overlap never pads a strong answer.
_RELATIVE_FLOOR = 0.6


def _explanation_text(text: str) -> list[str]:
    """Docstring bodies and comment lines of a chunk, unsplit."""
    parts = [body for _, body in _DOCSTRING_RE.findall(text)]
    parts += [
        line.strip().lstrip("#:").strip()
        for line in text.splitlines()
        if line.strip().startswith("#") and not line.strip().startswith("#!")
    ]
    return parts


#: A slice of a text, as ``(start, end)`` character offsets.
_Span = tuple[int, int]
#: Two backticks, read as one (reST inline literals).
_DOUBLE_TICK_RE = re.compile(r"(`)`")


def _lines(text: str, base: int = 0) -> list[tuple[str, int]]:
    """``text.splitlines()``, each line paired with its offset plus ``base``."""
    out: list[tuple[str, int]] = []
    offset = base
    for line, with_end in zip(
        text.splitlines(), text.splitlines(keepends=True), strict=True
    ):
        out.append((line, offset))
        offset += len(with_end)
    return out


def _stripped(line: str, offset: int) -> tuple[str, int]:
    """``line.strip()`` and the offset of its first character."""
    return line.strip(), offset + len(line) - len(line.lstrip())


def _collapse(
    text: str, origin: list[int], pattern: re.Pattern[str], keep: int
) -> tuple[str, list[int]]:
    """``pattern.sub`` each match down to its group ``keep``, keeping offsets."""
    out: list[str] = []
    kept: list[int] = []
    last = 0
    for match in pattern.finditer(text):
        a, b = match.span(keep)
        out += [text[last : match.start()], text[a:b]]
        kept += origin[last : match.start()] + origin[a:b]
        last = match.end()
    out.append(text[last:])
    kept += origin[last:]
    return "".join(out), kept


def _explanation_spans(text: str) -> list[tuple[str, int, int]]:
    """Return the prose sentences of ``text`` and where each one was read.

    Sentences come from docstrings, then comments. Google-style section
    headers (``Args:``) are dropped and parameter labels (``k: How many...``)
    are stripped, so what remains reads as sentences.

    Returns:
        ``(sentence, start, end)`` for each sentence, where ``text[start:end]``
        is the stretch of code it was read from (it may run over several
        lines, and the sentence itself is normalized: joined lines, roles and
        double backticks reduced, a full stop added).
    """
    paragraphs: list[list[_Span]] = []
    for doc in _DOCSTRING_RE.finditer(text):
        current: list[_Span] = []
        for raw, offset in _lines(doc.group(2), doc.start(2)):
            line, start = _stripped(raw, offset)
            if not line or _SECTION_RE.match(line):
                if current:
                    paragraphs.append(current)
                    current = []
                continue
            if (_PARAM_RE.match(line) or _BULLET_RE.match(line)) and current:
                paragraphs.append(current)
                current = []
            bullet = _BULLET_RE.match(line)
            rest = line[bullet.end() :] if bullet else line
            label = _PARAM_RE.match(rest)
            skip = len(line) - len(rest) + (label.end() if label else 0)
            current.append((start + skip, start + len(line)))
        if current:
            paragraphs.append(current)
    comment: list[_Span] = []
    for raw, offset in _lines(text):
        line, start = _stripped(raw, offset)
        if line.startswith("#") and not line.startswith("#!"):
            marker = len(line) - len(line.lstrip("#:"))
            body, at = _stripped(line[marker:], start + marker)
            if body:
                comment.append((at, at + len(body)))
                continue
        if comment:
            paragraphs.append(comment)
            comment = []
    if comment:
        paragraphs.append(comment)

    found: list[tuple[str, int, int]] = []
    for pieces in paragraphs:
        para = " ".join(text[a:b] for a, b in pieces)
        # origin[i] is where para[i] sits in text; a joining space maps to
        # the end of the line before it.
        origin: list[int] = []
        for i, (a, b) in enumerate(pieces):
            origin += [*range(a, b), *([b] if i < len(pieces) - 1 else [])]
        para, origin = _collapse(para, origin, _DOUBLE_TICK_RE, 1)
        para, origin = _collapse(para, origin, _ROLE_RE, 1)
        last = 0
        cuts = [m.span() for m in _SENTENCE_END_RE.finditer(para)]
        for cut_start, cut_end in [*cuts, (len(para), len(para))]:
            raw_sentence = para[last:cut_start]
            first = last + len(raw_sentence) - len(raw_sentence.lstrip())
            last = cut_end
            sentence = raw_sentence.strip()
            if len(sentence) < 20 or len(_terms(sentence)) < 3:
                continue
            if len(sentence) > _MAX_SENTENCE_CHARS:
                sentence = sentence[:_MAX_SENTENCE_CHARS].rsplit(" ", 1)[0]
                end = first + len(sentence)
                sentence += "…"
            else:
                end = first + len(sentence)
                if sentence[-1] not in ".!?…":
                    sentence += "."
            found.append((sentence, origin[first], origin[end - 1] + 1))
    return found


def _explanations(text: str) -> list[str]:
    """Return the prose sentences a chunk contains (see :func:`_explanation_spans`)."""
    return [sentence for sentence, _, _ in _explanation_spans(text)]


def quote_spans(text: str, answer: str, citation: int) -> list[dict[str, Any]]:
    """Find where the sentences an extractive answer quotes sit in the cited code.

    Args:
        text: The code the answer cites as ``[citation]``.
        answer: An answer from :func:`synthesize_local`.
        citation: The citation number of ``text`` in ``answer``.

    Returns:
        One ``{"text", "start", "end"}`` per quoted sentence, in the order of
        ``text``: the sentence exactly as the answer prints it, and the
        character range of ``text`` it was read from.
    """
    return [
        {"text": sentence, "start": start, "end": end}
        for sentence, start, end in _explanation_spans(text)
        if f"{sentence} [{citation}]" in answer
    ]


def _location(chunk: Chunk) -> str:
    if chunk.symbol in {"<module>", "<unparsed>"}:
        return f"the `{chunk.path}` module"
    lines = f"lines {chunk.start_line}-{chunk.end_line}"
    return f"`{chunk.symbol}` in {chunk.path} ({lines})"


def synthesize_local(
    question: str,
    chunks: Sequence[Chunk],
    idf: Mapping[str, float] | None = None,
) -> str:
    """Compose a grounded, cited answer by extracting sentences from passages.

    Args:
        question: The user's question; its content terms select sentences.
        chunks: Retrieved passages, most relevant first.
        idf: Optional term weights (from :class:`LexicalIndex`); rare terms
            then count for more when matching sentences to the question.

    Returns:
        A short answer. It names the top passage, then quotes up to three
        docstring or comment sentences that share terms with the question, each
        followed by the ``[n]`` of the passage it came from. When no sentence
        matches, it quotes the top passage's signature line instead.
    """
    if not chunks:
        return "No relevant passages were found in the indexed codebase."
    weights = idf or {}
    default = weights.get("", 1.0)
    query = set(_terms(question))
    # With three or more content terms, one shared word is usually incidental.
    needed = 2 if len(query) >= 3 else 1

    scored: list[tuple[float, int, int, str]] = []
    for rank, chunk in enumerate(chunks[:4]):
        for order, sentence in enumerate(_explanations(chunk.text)):
            shared = query & set(_terms(sentence))
            if len(shared) < needed:
                continue
            score = sum(weights.get(t, default) for t in shared)
            score *= 1.0 / (1.0 + 0.35 * rank)
            scored.append((score, rank, order, sentence))

    chosen: list[tuple[int, int, str]] = []
    per_chunk: Counter[int] = Counter()
    best = max((x[0] for x in scored), default=0.0)
    for score, rank, order, sentence in sorted(scored, key=lambda x: -x[0]):
        if score < _RELATIVE_FLOOR * best:
            break
        if len(chosen) >= _MAX_SENTENCES or per_chunk[rank] >= _MAX_PER_CHUNK:
            continue
        if any(sentence == c[2] for c in chosen):
            continue
        chosen.append((rank, order, sentence))
        per_chunk[rank] += 1

    top = chunks[0]
    answer = f"The closest match is {_location(top)} [1]."
    if not chosen:
        signature = _citation_line(top.text)
        if signature:
            answer += f" Its definition reads `{signature}`."
    for rank, _, sentence in sorted(chosen):
        answer += f" {sentence} [{rank + 1}]"
    cited = {rank for rank, _, _ in chosen}
    extra = [
        f"[{i + 1}] {_location(c)}"
        for i, c in enumerate(chunks[1:4], start=1)
        if i not in cited
    ]
    if extra:
        answer += " See also " + "; ".join(extra) + "."
    return answer
