"""
UnifiedMemoryBackend — Unified Memory Storage Layer (SQLite + FAISS)
=====================================================================

Persistent storage architecture:
  - SQLite: disk persistence, stores raw text, metadata, embedding vectors
  - FAISS IndexFlatIP: in-memory vector index, provides approximate nearest neighbor search
  - Complementary: SQLite ensures data durability, FAISS ensures retrieval speed

Fields stored per memory:
  - text:          raw memory text
  - session_id:    session identifier
  - conversation_id: conversation identifier
  - time:          LOCOMO native timestamp
  - embedding:     gte-Qwen2-1.5B generated 1536-dim normalized vector
  - metadata:      JSON extra metadata
  - created_at:    write time to database

Each baseline/our method only needs to implement its own retrieve() strategy,
add_memory() uniformly writes to this backend, ensuring "the same database".
"""

import datetime
import json
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class UnifiedMemoryBackend:
    """Unified memory backend: SQLite persistence + FAISS in-memory vector index"""

    def __init__(self, embedding_fn=None, dim: int = None, db_path: str = None):
        """
        Args:
            embedding_fn: callable(text) -> np.ndarray, unified embedding generator
            dim: embedding dimension. If not provided, auto-detected from embedding_fn; falls back to 1536 if detection fails.
            db_path: SQLite database path, defaults to results/unified_memory.db
        """
        self.embedding_fn = embedding_fn
        self.memories: list = []          # List[Dict] raw memories (in-memory cache)
        self._embeddings: list = []       # List[np.ndarray] corresponding embeddings
        self._faiss_index = None          # faiss.IndexFlatIP
        self._embeddings_matrix = None    # np.ndarray (N, dim)

        # Dynamically detect embedding dimension
        if dim is not None:
            self.dim = dim
        elif embedding_fn is not None:
            try:
                sample = np.asarray(embedding_fn(""), dtype=np.float32)
                self.dim = int(sample.shape[0]) if sample.ndim == 1 else int(sample.shape[-1])
            except Exception:
                self.dim = 1536
        else:
            self.dim = 1536

        # SQLite persistence
        if db_path is None:
            db_dir = Path(__file__).parent / "results"
            db_dir.mkdir(parents=True, exist_ok=True)
            db_path = db_dir / "unified_memory.db"
        else:
            db_dir = Path(db_path).parent
            db_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = str(db_path)
        # Persistent connection: avoids I/O bottleneck and database-locked risks from per-memory open/close
        self._conn = sqlite3.connect(self.db_path)
        self._init_db()

    # ------------------------------------------------------------------
    # SQLite internal utilities
    # ------------------------------------------------------------------

    def _init_db(self):
        """Initialize SQLite table schema (auto-handles schema changes)"""
        # Check if table exists but schema mismatches (e.g., old schema missing text column)
        cur = self._conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='memories'")
        table_exists = cur.fetchone() is not None
        if table_exists:
            cur = self._conn.execute("PRAGMA table_info(memories)")
            columns = {row[1] for row in cur.fetchall()}
            if "text" not in columns:
                # Old schema incompatible, drop and recreate
                self._conn.execute("DROP TABLE memories")
                self._conn.execute("DROP TABLE IF EXISTS meta")
                table_exists = False

        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                session_id TEXT,
                conversation_id TEXT,
                time TEXT,
                embedding BLOB,
                metadata TEXT,
                created_at TEXT
            )
        """)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        self._conn.commit()

    def _persist_memory(self, mem: dict, emb: np.ndarray):
        """Write single memory to SQLite (reuse persistent connection)"""
        self._conn.execute(
            """
            INSERT INTO memories (text, session_id, conversation_id, time, embedding, metadata, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mem.get("text", ""),
                mem.get("session_id", ""),
                mem.get("conversation_id", ""),
                mem.get("time", ""),
                emb.tobytes() if emb is not None else None,
                json.dumps({k: v for k, v in mem.items() if k not in ("text", "session_id", "conversation_id", "time", "embedding")}),
                datetime.datetime.now().isoformat(),
            ),
        )
        self._conn.commit()

    def clear_persistent_storage(self):
        """Clear all data in SQLite (call for a fresh experiment)"""
        self._conn.execute("DELETE FROM memories")
        self._conn.execute("DELETE FROM meta")
        self._conn.commit()

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def add_memory(self, mem: dict) -> None:
        """Add a memory to in-memory cache + SQLite persistence. If mem already contains a precomputed embedding, reuse it directly; otherwise encode on-the-fly.
        
        If precomputed embedding dimension does not match backend self.dim (e.g., switched embedding model), automatically ignore and re-encode."""
        self.memories.append(mem)
        emb = mem.get("embedding")
        if emb is not None:
            emb_arr = np.asarray(emb, dtype=np.float32)
            if emb_arr.shape[-1] != self.dim:
                # Dimension mismatch: precomputed embedding from different model, needs re-encoding
                emb = None
        if emb is None and self.embedding_fn is not None:
            emb = self.embedding_fn(mem.get("text", ""))
        if emb is None:
            emb = np.zeros(self.dim, dtype=np.float32)
        emb_arr = np.asarray(emb, dtype=np.float32)
        self._embeddings.append(emb_arr)
        # Persist to SQLite
        self._persist_memory(mem, emb_arr)
        # Mark index as invalid
        self._faiss_index = None
        self._embeddings_matrix = None

    def add_memories(self, memories: list) -> None:
        """Batch add memories, greatly reducing SQLite commit overhead.

        For scenarios like LongMemEval where a single conversation contains thousands of memories,
        batch insertion is 10-50x faster than per-item add_memory."""
        if not memories:
            return
        self.memories.extend(memories)
        
        # Batch compute embeddings
        embeddings = []
        persist_rows = []
        for mem in memories:
            emb = mem.get("embedding")
            if emb is not None:
                emb_arr = np.asarray(emb, dtype=np.float32)
                if emb_arr.shape[-1] != self.dim:
                    emb = None
            if emb is None and self.embedding_fn is not None:
                emb = self.embedding_fn(mem.get("text", ""))
            if emb is None:
                emb = np.zeros(self.dim, dtype=np.float32)
            emb_arr = np.asarray(emb, dtype=np.float32)
            embeddings.append(emb_arr)
            persist_rows.append((
                mem.get("text", ""),
                mem.get("session_id", ""),
                mem.get("conversation_id", ""),
                mem.get("time", ""),
                emb_arr.tobytes(),
                json.dumps({k: v for k, v in mem.items() if k not in ("text", "session_id", "conversation_id", "time", "embedding")}),
                datetime.datetime.now().isoformat(),
            ))
        
        self._embeddings.extend(embeddings)
        # Batch persist to SQLite (single commit)
        self._conn.executemany(
            """
            INSERT INTO memories (text, session_id, conversation_id, time, embedding, metadata, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            persist_rows,
        )
        self._conn.commit()
        # Mark index as invalid
        self._faiss_index = None
        self._embeddings_matrix = None

    def reset(self) -> None:
        """Clear all data (conversation-level isolation): in-memory cache + FAISS index + SQLite"""
        self.memories.clear()
        self._embeddings.clear()
        self._faiss_index = None
        self._embeddings_matrix = None
        self.clear_persistent_storage()

    # ------------------------------------------------------------------
    # Storage structure description
    # ------------------------------------------------------------------

    def describe(self) -> str:
        """Return storage structure description of the memory system"""
        lines = [
            "[MemorySystem Architecture] SQLite + FAISS Hybrid Storage",
            "  Table: memories",
            "    - id             : INTEGER PRIMARY KEY (auto-increment)",
            "    - text           : TEXT  — raw memory text",
            "    - session_id     : TEXT  — session identifier",
            "    - conversation_id: TEXT  — conversation identifier",
            "    - time           : TEXT  — LOCOMO native timestamp",
            "    - embedding      : BLOB  — gte-Qwen2-1.5B 1536-dim vector (float32)",
            "    - metadata       : TEXT  — JSON extra metadata",
            "    - created_at     : TEXT  — write time (ISO-8601)",
            "  Index: FAISS IndexFlatIP (inner product after L2 normalization = cosine similarity)",
        ]
        return "\n".join(lines)

    def get_storage_stats(self) -> dict:
        """Return current SQLite storage statistics"""
        cur = self._conn.execute("SELECT COUNT(*), COALESCE(SUM(LENGTH(text)), 0) FROM memories")
        count, total_text_len = cur.fetchone()
        cur = self._conn.execute("SELECT COUNT(DISTINCT session_id), COUNT(DISTINCT conversation_id) FROM memories")
        n_sessions, n_convs = cur.fetchone()
        return {
            "total_memories": count,
            "total_text_chars": total_text_len,
            "distinct_sessions": n_sessions,
            "distinct_conversations": n_convs,
        }

    def close(self):
        """Close SQLite persistent connection (call before process exit)"""
        if hasattr(self, '_conn') and self._conn:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def __del__(self):
        self.close()

    # ------------------------------------------------------------------
    # Read / retrieval interface
    # ------------------------------------------------------------------

    @property
    def embeddings_matrix(self) -> np.ndarray:
        """(N, dim) embeddings matrix, built lazily on demand"""
        if self._embeddings_matrix is None and self._embeddings:
            self._embeddings_matrix = np.stack(self._embeddings).astype(np.float32)
        return self._embeddings_matrix

    def _ensure_faiss(self):
        """Lazily build FAISS IndexFlatIP (inner product after L2 normalization = cosine similarity)"""
        if self._faiss_index is not None:
            return
        if not self._embeddings:
            return
        import faiss
        embs = self.embeddings_matrix.copy()
        faiss.normalize_L2(embs)
        self._faiss_index = faiss.IndexFlatIP(self.dim)
        self._faiss_index.add(embs)

    def vector_search(self, query_emb: np.ndarray, top_k: int = 5) -> list:
        """
        Basic vector retrieval: returns [(memory_idx, cosine_score), ...] sorted by score descending
        """
        self._ensure_faiss()
        if self._faiss_index is None or len(self.memories) == 0:
            return []
        q = np.asarray(query_emb, dtype=np.float32).reshape(1, -1)
        import faiss
        faiss.normalize_L2(q)
        k = min(top_k, len(self.memories))
        scores, indices = self._faiss_index.search(q, k)
        return [
            (int(idx), float(score))
            for idx, score in zip(indices[0], scores[0])
            if idx >= 0
        ]

    def get_memory(self, idx: int) -> dict:
        return self.memories[idx]

    def get_all_memories(self) -> list:
        return list(self.memories)

    def get_embeddings_matrix(self) -> np.ndarray:
        return self.embeddings_matrix

    def __len__(self) -> int:
        return len(self.memories)
