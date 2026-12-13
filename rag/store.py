
"""Persistent SQLite + FAISS vector store with parent-child support."""
from __future__ import annotations

import os
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import faiss
import numpy as np


@dataclass
class Chunk:
    id: int
    doc_id: int
    doc_name: str
    chunk_idx: int
    page: Optional[int]
    text: str
    parent_id: Optional[int] = None
    parent_text: Optional[str] = None


class VectorStore:
    def __init__(self, index_dir: Path, dim: int):
        self.dir = Path(index_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self.index_path = self.dir / "faiss.index"
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(
            self.dir / "chunks.db",
            check_same_thread=False,
        )
        self.conn.row_factory = sqlite3.Row
        self._init_db()
        self.index = self._load_or_rebuild()

    def _init_db(self) -> None:
        with self.lock:
            self.conn.executescript(
                """
                PRAGMA foreign_keys = ON;
                PRAGMA journal_mode = WAL;

                CREATE TABLE IF NOT EXISTS meta(
                    key TEXT PRIMARY KEY,
                    value TEXT
                );

                CREATE TABLE IF NOT EXISTS documents(
                    doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    sha256 TEXT NOT NULL,
                    n_chunks INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS parent_chunks(
                    parent_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER NOT NULL REFERENCES documents(doc_id)
                        ON DELETE CASCADE,
                    parent_idx INTEGER NOT NULL,
                    page INTEGER,
                    text TEXT NOT NULL,
                    UNIQUE(doc_id, parent_idx)
                );

                CREATE TABLE IF NOT EXISTS chunks(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER NOT NULL REFERENCES documents(doc_id)
                        ON DELETE CASCADE,
                    chunk_idx INTEGER NOT NULL,
                    page INTEGER,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    parent_id INTEGER REFERENCES parent_chunks(parent_id)
                        ON DELETE SET NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
                """
            )

            # Migrate databases created before parent-child support.
            columns = {
                row["name"]
                for row in self.conn.execute("PRAGMA table_info(chunks)")
            }
            if "parent_id" not in columns:
                self.conn.execute(
                    "ALTER TABLE chunks ADD COLUMN parent_id INTEGER"
                )
                self.conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_chunks_parent ON chunks(parent_id)"
                )
                self.conn.commit()

            row = self.conn.execute(
                "SELECT value FROM meta WHERE key='dim'"
            ).fetchone()

            if row is None:
                self.conn.execute(
                    "INSERT INTO meta VALUES('dim', ?)",
                    (str(self.dim),),
                )
                self.conn.commit()
            elif int(row["value"]) != self.dim:
                raise ValueError(
                    f"Existing index was built with EMBED_DIM={row['value']} "
                    f"but current setting is {self.dim}. Set EMBED_DIM to "
                    "the existing value or rebuild the index."
                )

    def _new_index(self) -> faiss.Index:
        return faiss.IndexIDMap2(faiss.IndexFlatIP(self.dim))

    def _count(self) -> int:
        return self.conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]

    def _load_or_rebuild(self) -> faiss.Index:
        if self.index_path.exists():
            try:
                idx = faiss.read_index(str(self.index_path))
                if idx.d == self.dim and idx.ntotal == self._count():
                    return idx
            except Exception:
                pass
        return self.rebuild_index()

    def rebuild_index(self) -> faiss.Index:
        with self.lock:
            idx = self._new_index()
            rows = self.conn.execute(
                "SELECT id, embedding FROM chunks ORDER BY id"
            ).fetchall()

            if rows:
                ids = np.asarray(
                    [r["id"] for r in rows],
                    dtype=np.int64,
                )
                vecs = np.vstack([
                    np.frombuffer(r["embedding"], dtype=np.float32)
                    for r in rows
                ])
                idx.add_with_ids(np.ascontiguousarray(vecs), ids)

            self.index = idx
            self._save()
            return idx

    def _save(self) -> None:
        tmp = self.index_path.with_suffix(".tmp")
        faiss.write_index(self.index, str(tmp))
        os.replace(tmp, self.index_path)

    def reload(self) -> None:
        with self.lock:
            self.index = self._load_or_rebuild()

    def add_document(
        self,
        name: str,
        sha256: str,
        pieces: list[dict],
        embeddings: np.ndarray,
    ) -> int:
        """Replace a document.

        Each piece has text, page and chunk_idx. Parent-child pieces may
        additionally contain parent_text and parent_idx.
        """
        if len(pieces) != len(embeddings):
            raise ValueError("Number of pieces must match number of embeddings")

        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[1] != self.dim:
            raise ValueError(
                f"Expected embeddings with shape (n, {self.dim})"
            )

        with self.lock:
            self.delete_document(name)

            cur = self.conn.cursor()
            cur.execute(
                """
                INSERT INTO documents(name, sha256, n_chunks, created_at)
                VALUES(?,?,?,?)
                """,
                (
                    name,
                    sha256,
                    len(pieces),
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                ),
            )
            doc_id = cur.lastrowid

            parent_ids = {}
            for piece in pieces:
                if piece.get("parent_text") is None:
                    continue

                parent_idx = int(piece["parent_idx"])
                if parent_idx in parent_ids:
                    continue

                cur.execute(
                    """
                    INSERT INTO parent_chunks(doc_id, parent_idx, page, text)
                    VALUES(?,?,?,?)
                    """,
                    (
                        doc_id,
                        parent_idx,
                        piece.get("page"),
                        piece["parent_text"],
                    ),
                )
                parent_ids[parent_idx] = cur.lastrowid

            ids = []
            for piece, embedding in zip(pieces, embeddings):
                parent_id = None
                if piece.get("parent_text") is not None:
                    parent_id = parent_ids[int(piece["parent_idx"])]

                cur.execute(
                    """
                    INSERT INTO chunks(
                        doc_id, chunk_idx, page, text, embedding, parent_id
                    )
                    VALUES(?,?,?,?,?,?)
                    """,
                    (
                        doc_id,
                        piece["chunk_idx"],
                        piece.get("page"),
                        piece["text"],
                        embedding.tobytes(),
                        parent_id,
                    ),
                )
                ids.append(cur.lastrowid)

            self.conn.commit()

            if ids:
                self.index.add_with_ids(
                    embeddings,
                    np.asarray(ids, dtype=np.int64),
                )
            self._save()
            return doc_id

    def delete_document(self, name: str) -> bool:
        with self.lock:
            row = self.conn.execute(
                "SELECT doc_id FROM documents WHERE name=?",
                (name,),
            ).fetchone()

            if row is None:
                return False

            ids = [
                r[0]
                for r in self.conn.execute(
                    "SELECT id FROM chunks WHERE doc_id=?",
                    (row["doc_id"],),
                )
            ]

            if ids:
                self.index.remove_ids(
                    np.asarray(ids, dtype=np.int64)
                )

            self.conn.execute(
                "DELETE FROM documents WHERE doc_id=?",
                (row["doc_id"],),
            )
            self.conn.commit()
            self._save()
            return True

    def search(self, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
        with self.lock:
            if self.index.ntotal == 0:
                return []

            q = np.ascontiguousarray(
                qvec.reshape(1, -1),
                dtype=np.float32,
            )
            scores, ids = self.index.search(
                q,
                min(k, self.index.ntotal),
            )
            return [
                (int(i), float(s))
                for i, s in zip(ids[0], scores[0])
                if i != -1
            ]

    def get_chunks(self, ids: list[int]) -> dict[int, Chunk]:
        if not ids:
            return {}

        with self.lock:
            placeholders = ",".join("?" * len(ids))
            rows = self.conn.execute(
                f"""
                SELECT
                    c.id, c.doc_id, d.name, c.chunk_idx, c.page, c.text,
                    c.parent_id, p.text AS parent_text
                FROM chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                LEFT JOIN parent_chunks p ON p.parent_id = c.parent_id
                WHERE c.id IN ({placeholders})
                """,
                ids,
            ).fetchall()

        return {
            r["id"]: Chunk(
                id=r["id"],
                doc_id=r["doc_id"],
                doc_name=r["name"],
                chunk_idx=r["chunk_idx"],
                page=r["page"],
                text=r["text"],
                parent_id=r["parent_id"],
                parent_text=r["parent_text"],
            )
            for r in rows
        }

    def all_texts(self) -> list[tuple[int, str]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, text FROM chunks ORDER BY id"
            ).fetchall()
            return [(r["id"], r["text"]) for r in rows]

    def signature(self) -> tuple[int, int]:
        with self.lock:
            row = self.conn.execute(
                "SELECT COUNT(*), COALESCE(MAX(id), 0) FROM chunks"
            ).fetchone()
            return int(row[0]), int(row[1])

    def get_document(self, name: str) -> Optional[dict]:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM documents WHERE name=?",
                (name,),
            ).fetchone()
            return dict(row) if row else None

    def list_documents(self) -> list[dict]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM documents ORDER BY created_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def stats(self) -> dict:
        with self.lock:
            n_docs = self.conn.execute(
                "SELECT COUNT(*) FROM documents"
            ).fetchone()[0]
            return {
                "documents": n_docs,
                "chunks": self._count(),
                "vectors": int(self.index.ntotal),
                "dim": self.dim,
            }

    def close(self) -> None:
        """Close SQLite cleanly (useful for tests and CLI scripts)."""
        with self.lock:
            self.conn.close()
