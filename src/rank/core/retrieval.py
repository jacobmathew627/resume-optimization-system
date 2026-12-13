"""Section-aware resume chunking and in-memory hybrid retrieval."""

from collections import Counter
from dataclasses import dataclass
import math
import re
import sqlite3
import struct
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from rank.config import get_settings

# Split resume text into bounded passages while retaining recognizable sections.
@dataclass(frozen=True)
class ResumeChunk:
    chunk_id: str
    section: str
    text: str


def _section_for_heading(line: str) -> Optional[str]:
    heading = re.sub(r"[\s:|\-]+$", "", line.strip()).strip()
    heading = re.sub(r"^[#\s]+|[#\s]+$", "", heading)
    section_key = re.sub(r"[\s:/-]+", "_", heading.casefold())
    return get_settings().documents.section_aliases.get(section_key)


def chunk_resume_sections(
    resume_text: str,
    max_words: Optional[int] = None,
    overlap_words: Optional[int] = None,
) -> List[ResumeChunk]:
    """Split text by resume section, then into bounded, overlapping word windows."""
    retrieval_settings = get_settings().retrieval
    max_words = (
        retrieval_settings.chunk_words if max_words is None else max_words
    )
    overlap_words = (
        retrieval_settings.overlap_words if overlap_words is None else overlap_words
    )
    if max_words < 1 or overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("Require max_words > overlap_words >= 0.")

    sections: List[Tuple[str, List[str]]] = []
    current_name = get_settings().documents.general_section
    current_lines: List[str] = []
    for raw_line in re.split(r"[\r\n]+", resume_text or ""):
        line = raw_line.strip()
        if not line:
            continue
        heading = _section_for_heading(line)
        if heading:
            if current_lines:
                sections.append((current_name, current_lines))
            current_name, current_lines = heading, []
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_name, current_lines))

    chunks: List[ResumeChunk] = []
    for section, lines in sections:
        words = " ".join(lines).split()
        if not words:
            continue
        start = 0
        while start < len(words):
            end = min(start + max_words, len(words))
            chunks.append(
                ResumeChunk(
                    chunk_id="R{}".format(len(chunks) + 1),
                    section=section,
                    text=" ".join(words[start:end]),
                )
            )
            if end == len(words):
                break
            start = end - overlap_words
    return chunks


def tokenize_text(text: str, stopwords: Optional[Sequence[str]] = None) -> List[str]:
    retrieval_settings = get_settings().retrieval
    excluded = set(stopwords) if stopwords is not None else retrieval_settings.stopwords
    return [
        token
        for token in re.findall(r"[a-z0-9+#.]+", (text or "").lower())
        if len(token) >= retrieval_settings.minimum_token_length
        and token not in excluded
    ]


# Normalize embeddings before storing or comparing vectors.

def _unit_vector(values: Iterable[float]) -> Tuple[float, ...]:
    vector = tuple(float(value) for value in values)
    if not vector or not all(math.isfinite(value) for value in vector):
        raise ValueError("Embeddings must be non-empty finite vectors.")
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        raise ValueError("Embedding vectors must not be zero.")
    return tuple(value / norm for value in vector)


# Combine BM25 and cosine rankings in a temporary SQLite index.

class InMemoryVectorStore:
    """Ephemeral SQLite-backed vector index with exact cosine search."""

    def __init__(self) -> None:
        self._settings = get_settings().retrieval
        self._db = sqlite3.connect(":memory:")
        self._db.execute(
            "CREATE TABLE chunks (id TEXT PRIMARY KEY, section TEXT, text TEXT, "
            "tokens TEXT, vector BLOB, dimensions INTEGER)"
        )

    def add(
        self,
        chunks: Sequence[ResumeChunk],
        vectors: Optional[Sequence[Iterable[float]]] = None,
    ) -> None:
        if vectors is not None and len(chunks) != len(vectors):
            raise ValueError("Each chunk must have exactly one embedding.")
        vector_rows = (
            [_unit_vector(vector) for vector in vectors]
            if vectors is not None
            else [None] * len(chunks)
        )
        for chunk, vector in zip(chunks, vector_rows):
            self._db.execute(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
                (
                    chunk.chunk_id,
                    chunk.section,
                    chunk.text,
                    " ".join(tokenize_text(chunk.text)),
                    struct.pack("{}f".format(len(vector)), *vector) if vector else None,
                    len(vector) if vector else None,
                ),
            )
        self._db.commit()

    def _rows(self) -> List[Tuple[str, str, str, str, Optional[Tuple[float, ...]]]]:
        rows = self._db.execute(
            "SELECT id, section, text, tokens, vector, dimensions FROM chunks"
        ).fetchall()
        return [
            (
                row[0],
                row[1],
                row[2],
                row[3],
                struct.unpack("{}f".format(row[5]), row[4])
                if row[4] is not None
                else None,
            )
            for row in rows
        ]

    def search(
        self,
        query: str,
        query_vector: Optional[Iterable[float]],
        top_k: Optional[int] = None,
    ) -> List[Dict[str, object]]:
        rows = self._rows()
        top_k = self._settings.top_k if top_k is None else top_k
        if not rows or top_k < 1:
            return []

        query_terms = tokenize_text(query, self._settings.stopwords)
        document_terms = [
            tokenize_text(row[2], self._settings.stopwords) for row in rows
        ]
        document_frequency = Counter(
            term for terms in document_terms for term in set(terms)
        )
        average_length = sum(map(len, document_terms)) / max(1, len(document_terms))
        lexical_scores: Dict[str, float] = {}
        for (chunk_id, _, _, _, _), terms in zip(rows, document_terms):
            counts = Counter(terms)
            score = 0.0
            for term in set(query_terms):
                frequency = counts[term]
                if not frequency:
                    continue
                idf = math.log(
                    1 + (len(rows) - document_frequency[term] + 0.5)
                    / (document_frequency[term] + 0.5)
                )
                denominator = frequency + self._settings.bm25_k1 * (
                    1
                    - self._settings.bm25_b
                    + self._settings.bm25_b
                    * len(terms)
                    / max(1.0, average_length)
                )
                score += (
                    idf
                    * frequency
                    * (self._settings.bm25_k1 + 1)
                    / denominator
                )
            lexical_scores[chunk_id] = score

        lexical_rank = {
            chunk_id: rank
            for rank, (chunk_id, score) in enumerate(
                sorted(lexical_scores.items(), key=lambda item: (-item[1], item[0])),
                1,
            )
            if score > 0
        }
        semantic_rank: Dict[str, int] = {}
        semantic_scores: Dict[str, float] = {}
        if query_vector is not None:
            query_unit = _unit_vector(query_vector)
            for chunk_id, _, _, _, vector in rows:
                if vector is None:
                    continue
                if len(query_unit) != len(vector):
                    raise ValueError("Query and document embedding sizes do not match.")
                semantic_scores[chunk_id] = sum(a * b for a, b in zip(query_unit, vector))
            semantic_rank = {
                chunk_id: rank
                for rank, (chunk_id, _) in enumerate(
                    sorted(
                        semantic_scores.items(),
                        key=lambda item: (-item[1], item[0]),
                    ),
                    1,
                )
            }

        def rank_contribution(ranks, chunk_id):
            rank = ranks.get(chunk_id)
            return (
                1 / (self._settings.reciprocal_rank_constant + rank)
                if rank
                else 0
            )

        reciprocal_rank_scores = {
            row[0]: rank_contribution(lexical_rank, row[0])
            + rank_contribution(semantic_rank, row[0])
            for row in rows
        }
        ranked_ids = sorted(
            reciprocal_rank_scores,
            key=lambda chunk_id: (-reciprocal_rank_scores[chunk_id], chunk_id),
        )[:top_k]
        by_id = {row[0]: row for row in rows}
        return [
            {
                "id": chunk_id,
                "section": by_id[chunk_id][1],
                "text": by_id[chunk_id][2],
                "lexical_score": lexical_scores[chunk_id],
                "semantic_score": semantic_scores.get(chunk_id),
                "retrieval_score": reciprocal_rank_scores[chunk_id],
            }
            for chunk_id in ranked_ids
        ]

    def close(self) -> None:
        self._db.close()
