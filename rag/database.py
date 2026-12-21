import os
import sqlite3
import numpy as np


class SQLiteVectorStore:
    """SQLite-backed vector store using Python's built-in sqlite3 module."""

    def __init__(self, db_path):
        self.db_path = db_path
        self._initialized = False

    def _connect(self):
        parent = os.path.dirname(self.db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self):
        if self._initialized:
            return
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    document TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks (source)"
            )
            conn.commit()
        self._initialized = True

    def count(self):
        self._ensure_schema()
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS total FROM chunks").fetchone()
            return int(row["total"]) if row else 0

    def add(self, ids, documents, embeddings, metadatas):
        if not ids:
            return
        self._ensure_schema()
        rows = [
            (
                chunk_id,
                meta["source"],
                int(meta["page"]),
                doc,
                np.asarray(emb, dtype=np.float32).tobytes(),
            )
            for chunk_id, doc, emb, meta in zip(ids, documents, embeddings, metadatas)
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO chunks (id, source, page, document, embedding)
                VALUES (?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()

    def delete(self, where=None):
        if not where or "source" not in where:
            return
        self._ensure_schema()
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE source = ?", (where["source"],))
            conn.commit()

    def list_sources(self):
        self._ensure_schema()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT source FROM chunks ORDER BY source ASC"
            ).fetchall()
            return [row["source"] for row in rows]

    def get(self, where=None, limit=None, include=None):
        self._ensure_schema()
        query = "SELECT id, source, page, document FROM chunks"
        params = []
        if where and "source" in where:
            query += " WHERE source = ?"
            params.append(where["source"])
        query += " ORDER BY rowid ASC"
        if limit is not None:
            query += " LIMIT ?"
            params.append(int(limit))

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        return {
            "ids": [row["id"] for row in rows],
            "documents": [row["document"] for row in rows],
            "metadatas": [
                {"source": row["source"], "page": row["page"]} for row in rows
            ],
        }

    def query(self, query_embeddings, n_results=5, where=None):
        self._ensure_schema()
        query = "SELECT source, page, document, embedding FROM chunks"
        params = []
        if where and "source" in where:
            query += " WHERE source = ?"
            params.append(where["source"])

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        if not rows:
            empty = [[] for _ in query_embeddings]
            return {"documents": empty, "metadatas": empty, "distances": empty}

        vectors = [np.frombuffer(row["embedding"], dtype=np.float32) for row in rows]
        matrix = np.vstack(vectors)
        q_matrix = np.asarray(query_embeddings, dtype=np.float32)

        # Squared L2 distance across normalized 384-dim vectors
        diffs = matrix[None, :, :] - q_matrix[:, None, :]
        dists = np.sum(diffs * diffs, axis=2)

        k = min(n_results, len(rows))
        out_docs, out_metas, out_dists = [], [], []
        for row_dists in dists:
            top_indices = np.argsort(row_dists)[:k]
            out_docs.append([rows[i]["document"] for i in top_indices])
            out_metas.append(
                [{"source": rows[i]["source"], "page": rows[i]["page"]} for i in top_indices]
            )
            out_dists.append([float(row_dists[i]) for i in top_indices])

        return {"documents": out_docs, "metadatas": out_metas, "distances": out_dists}


class SQLiteChatStore:
    """SQLite-backed conversation history store."""

    def __init__(self, db_path, max_messages=10):
        self.db_path = db_path
        self.max_messages = max_messages
        self._initialized = False

    def _connect(self):
        parent = os.path.dirname(self.db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self):
        if self._initialized:
            return
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chat_session ON chat_messages (session_id, id)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS last_sources (
                    session_id TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    PRIMARY KEY (session_id, position)
                )
                """
            )
            conn.commit()
        self._initialized = True

    def get_history(self, session_id):
        self._ensure_schema()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content
                FROM chat_messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, self.max_messages),
            ).fetchall()
        return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]

    def add_exchange(self, session_id, user_text, assistant_text):
        self._ensure_schema()
        with self._connect() as conn:
            conn.executemany(
                "INSERT INTO chat_messages (session_id, role, content) VALUES (?, ?, ?)",
                [
                    (session_id, "user", user_text),
                    (session_id, "assistant", assistant_text),
                ],
            )
            conn.execute(
                """
                DELETE FROM chat_messages
                WHERE session_id = ?
                  AND id NOT IN (
                      SELECT id FROM chat_messages
                      WHERE session_id = ?
                      ORDER BY id DESC
                      LIMIT ?
                  )
                """,
                (session_id, session_id, self.max_messages),
            )
            conn.commit()

    def get_last_sources(self, session_id):
        self._ensure_schema()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT source, page, text
                FROM last_sources
                WHERE session_id = ?
                ORDER BY position ASC
                """,
                (session_id,),
            ).fetchall()
        return [
            {"source": row["source"], "page": row["page"], "text": row["text"]}
            for row in rows
        ]

    def set_last_sources(self, session_id, sources):
        self._ensure_schema()
        with self._connect() as conn:
            conn.execute("DELETE FROM last_sources WHERE session_id = ?", (session_id,))
            if sources:
                rows = [
                    (session_id, idx, item["source"], int(item["page"]), item["text"])
                    for idx, item in enumerate(sources)
                ]
                conn.executemany(
                    """
                    INSERT INTO last_sources (session_id, position, source, page, text)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            conn.commit()

    def clear(self, session_id):
        self._ensure_schema()
        with self._connect() as conn:
            conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM last_sources WHERE session_id = ?", (session_id,))
            conn.commit()
