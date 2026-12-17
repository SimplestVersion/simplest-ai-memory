"""SQLite sticky-note memory store + transparent TF-IDF/keyword retriever.

Supports two write modes so we can compare them directly:
- `overwrite` (real v3): updating an existing key marks the old note inactive
  and writes the current truth, recording every ADD/UPDATE in `audit_log`.
- `append_only` (ablation): every new extracted note is appended without
  retiring stale notes — mimicking naive vector/RAG memory that never edits.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "am",
        "an",
        "and",
        "are",
        "at",
        "be",
        "currently",
        "do",
        "for",
        "i",
        "in",
        "is",
        "it",
        "my",
        "now",
        "of",
        "on",
        "s",
        "the",
        "to",
        "what",
        "where",
        "who",
    }
)

# Small domain synonym map so a tiny local retriever connects natural questions
# ("birthday" -> "birth_month", "live" -> "city", "drive" -> "car") cleanly
# without needing a separate embedding model download.
_QUERY_EXPANSIONS: dict[str, list[str]] = {
    "birthday": ["birth", "month"],
    "born": ["birth", "month"],
    "live": ["city", "lives"],
    "allergic": ["allergy", "food"],
    "eat": ["allergy", "food"],
    "drive": ["car", "drives"],
    "vehicle": ["car"],
    "job": ["job", "title", "role", "work"],
    "work": ["job", "title", "programming", "language"],
    "code": ["programming", "language"],
    "coding": ["programming", "language"],
    "drink": ["coffee", "order"],
    "music": ["favorite", "band"],
    "pet": ["dog", "name"],
    "dog": ["dog", "name"],
    "sister": ["sister", "name"],
}


def tokenize(text: str) -> list[str]:
    words = [w for w in _TOKEN_RE.findall(text.lower()) if w not in _STOPWORDS]
    expanded = list(words)
    for w in words:
        if w in _QUERY_EXPANSIONS:
            expanded.extend(_QUERY_EXPANSIONS[w])
    return expanded


@dataclass(frozen=True)
class StickyNote:
    note_id: int
    fact_key: str
    value: str
    session_id: int
    active: bool


class StickyNoteStore:
    """In-memory or on-disk SQLite store for compact user sticky notes."""

    def __init__(self, db_path: str = ":memory:", mode: str = "overwrite") -> None:
        if mode not in ("overwrite", "append_only"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fact_key TEXT NOT NULL,
                value TEXT NOT NULL,
                session_id INTEGER NOT NULL,
                active INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                action TEXT NOT NULL,
                fact_key TEXT NOT NULL,
                old_value TEXT,
                new_value TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def upsert(self, fact_key: str, value: str, session_id: int) -> str:
        """Write or update a sticky note. Returns the action taken (ADD/UPDATE/NOOP)."""
        fact_key = fact_key.strip()
        value = value.strip()
        if not fact_key or not value:
            return "NOOP"

        cur = self.conn.execute(
            "SELECT id, value FROM notes WHERE fact_key = ? AND active = 1 ORDER BY id DESC LIMIT 1",
            (fact_key,),
        )
        existing = cur.fetchone()

        if existing is not None and existing["value"].strip().lower() == value.lower():
            return "NOOP"

        if self.mode == "overwrite":
            if existing is not None:
                old_val = existing["value"]
                self.conn.execute(
                    "UPDATE notes SET active = 0 WHERE fact_key = ? AND active = 1",
                    (fact_key,),
                )
                self.conn.execute(
                    "INSERT INTO notes (fact_key, value, session_id, active) VALUES (?, ?, ?, 1)",
                    (fact_key, value, session_id),
                )
                self.conn.execute(
                    "INSERT INTO audit_log (session_id, action, fact_key, old_value, new_value) VALUES (?, 'UPDATE', ?, ?, ?)",
                    (session_id, fact_key, old_val, value),
                )
                self.conn.commit()
                return "UPDATE"
            else:
                self.conn.execute(
                    "INSERT INTO notes (fact_key, value, session_id, active) VALUES (?, ?, ?, 1)",
                    (fact_key, value, session_id),
                )
                self.conn.execute(
                    "INSERT INTO audit_log (session_id, action, fact_key, old_value, new_value) VALUES (?, 'ADD', ?, NULL, ?)",
                    (session_id, fact_key, value),
                )
                self.conn.commit()
                return "ADD"
        else:
            # append_only: keep stale rows active right alongside the new row!
            old_val = existing["value"] if existing is not None else None
            action = "APPEND_CONFLICT" if existing is not None else "ADD"
            self.conn.execute(
                "INSERT INTO notes (fact_key, value, session_id, active) VALUES (?, ?, ?, 1)",
                (fact_key, value, session_id),
            )
            self.conn.execute(
                "INSERT INTO audit_log (session_id, action, fact_key, old_value, new_value) VALUES (?, ?, ?, ?, ?)",
                (session_id, action, fact_key, old_val, value),
            )
            self.conn.commit()
            return action

    def active_notes(self) -> list[StickyNote]:
        rows = self.conn.execute(
            "SELECT id, fact_key, value, session_id, active FROM notes WHERE active = 1 ORDER BY id ASC"
        ).fetchall()
        return [
            StickyNote(
                note_id=int(r["id"]),
                fact_key=str(r["fact_key"]),
                value=str(r["value"]),
                session_id=int(r["session_id"]),
                active=bool(r["active"]),
            )
            for r in rows
        ]

    def all_notes(self) -> list[StickyNote]:
        rows = self.conn.execute(
            "SELECT id, fact_key, value, session_id, active FROM notes ORDER BY id ASC"
        ).fetchall()
        return [
            StickyNote(
                note_id=int(r["id"]),
                fact_key=str(r["fact_key"]),
                value=str(r["value"]),
                session_id=int(r["session_id"]),
                active=bool(r["active"]),
            )
            for r in rows
        ]

    def audit_trail(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT id, session_id, action, fact_key, old_value, new_value FROM audit_log ORDER BY id ASC"
        ).fetchall()
        return [dict(r) for r in rows]

    def retrieve(self, query: str, top_k: int = 3) -> list[tuple[StickyNote, float]]:
        """Retrieve the top-k active sticky notes using TF-IDF cosine similarity."""
        notes = self.active_notes()
        if not notes:
            return []

        docs = [tokenize(f"{n.fact_key.replace('_', ' ')} {n.value}") for n in notes]
        q_tokens = tokenize(query)
        if not q_tokens:
            return [(n, 0.0) for n in notes[:top_k]]

        # Document frequency across active notes
        df: Counter[str] = Counter()
        for doc in docs:
            for term in set(doc):
                df[term] += 1
        n_docs = len(docs)

        def tfidf_vec(tokens: list[str]) -> dict[str, float]:
            tf = Counter(tokens)
            vec: dict[str, float] = {}
            for term, count in tf.items():
                idf = math.log((n_docs + 1) / (df.get(term, 0) + 1)) + 1.0
                vec[term] = count * idf
            return vec

        q_vec = tfidf_vec(q_tokens)
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scored: list[tuple[StickyNote, float]] = []
        for note, doc in zip(notes, docs):
            d_vec = tfidf_vec(doc)
            d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
            dot = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
            score = dot / (q_norm * d_norm)
            scored.append((note, round(score, 4)))

        # Sort by score descending; break ties deterministically by earliest note_id
        # (in append_only mode, this honestly puts older duplicate notes first if scores tie).
        scored.sort(key=lambda item: (-item[1], item[0].note_id))
        positive = [item for item in scored if item[1] > 0.0]
        if positive:
            return positive[:top_k]
        return scored[:top_k]


def format_notes_block(notes: list[StickyNote]) -> str:
    """Format sticky notes for injection into the hidden top of the system prompt."""
    if not notes:
        return "(none)"
    lines = [
        f"- User's {n.fact_key.replace('_', ' ')}: {n.value}"
        for n in notes
    ]
    return "\n".join(lines)
