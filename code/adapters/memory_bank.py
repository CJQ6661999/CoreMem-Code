"""
MemoryBank Baseline Adapter — Official Original Implementation Wrapper
=======================================================================

Calls baselines/MemoryBank-main/MemoryBank-main/memory_bank/memory_retrieval/forget_memory.py
Official source (adapted via langchain compatibility layer):
  - MemoryForgetterLoader: loads JSON and applies the Ebbinghaus forgetting curve
  - LocalMemoryRetrieval: FAISS vector search + date-based merging

Key modifications:
  - Data source is no longer maintained locally by self.memories; instead it is read uniformly from backend.memories,
    ensuring all methods operate on the same set of raw memories.
  - Official logic for forgetting curve, FAISS index building, and chunk-merge is fully preserved (perfect reproduction).
  - Embeddings are unified to gte-Qwen2-1.5B (via langchain HuggingFaceEmbeddings).
"""

import os
import sys
import json
import copy
import tempfile
import shutil
import datetime
import warnings
from typing import List, Dict, Tuple
from pathlib import Path

import numpy as np

# --- langchain version compatibility layer (sigma-memory environment uses langchain-core + langchain_community) ---
# Official forget_memory.py uses old langchain import paths; create module aliases
try:
    from langchain.docstore.document import Document
except ImportError:
    from langchain_core.documents import Document
    import langchain_core
    import langchain_community.embeddings.huggingface
    import langchain_community.vectorstores
    import langchain_community.document_loaders
    import langchain_text_splitters
    sys.modules['langchain'] = langchain_core
    sys.modules['langchain.embeddings.huggingface'] = langchain_community.embeddings.huggingface
    sys.modules['langchain.vectorstores'] = langchain_community.vectorstores
    sys.modules['langchain.docstore.document'] = langchain_core.documents
    sys.modules['langchain.document_loaders'] = langchain_community.document_loaders
    sys.modules['langchain.text_splitter'] = langchain_text_splitters

from adapters.base_adapter import BaseMemoryAdapter, _token_aware_truncate

# dateutil supports fuzzy parsing for LOCOMO dirty timestamps (e.g. "4:04 pm on 20 January, 2023")
try:
    from dateutil.parser import parse as _dateutil_parse
except ImportError:
    _dateutil_parse = None

# Suppress LangChain deprecation warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)


def _seperate_list(ls: List[int]) -> List[List[int]]:
    """MemoryBank official helper: segment a consecutive integer list"""
    lists = []
    if not ls:
        return lists
    ls1 = [ls[0]]
    for i in range(1, len(ls)):
        if ls[i-1] + 1 == ls[i]:
            ls1.append(ls[i])
        else:
            lists.append(ls1)
            ls1 = [ls[i]]
    lists.append(ls1)
    return lists


def _fixed_similarity_search_with_score_by_vector(
    self,
    embedding: List[float],
    k: int = 4,
) -> List[Tuple[Document, float]]:
    """Fixed version: replace exact source match with prefix match to fix the MemoryBank merge logic bug.

    The original official code requires doc0.metadata['source'] == doc.metadata['source'],
    but the source format is {user}_{date}_{i}, so different dialogue indices i on the same date never match.
    After the fix, rsplit('_', 1)[0] prefix matching is used (i.e. match by {user}_{date}).
    """
    scores, indices = self.index.search(np.array([embedding], dtype=np.float32), k)
    docs = []
    id_set = set()
    for j, i in enumerate(indices[0]):
        if i == -1:
            continue
        _id = self.index_to_docstore_id[i]
        doc = self.docstore.search(_id)
        id_set.add(i)
        docs_len = len(doc.page_content)
        for kk in range(1, max(i, len(self.index_to_docstore_id) - i)):
            for l in [i + kk, i - kk]:
                if 0 <= l < len(self.index_to_docstore_id):
                    _id0 = self.index_to_docstore_id[l]
                    doc0 = self.docstore.search(_id0)
                    if docs_len + len(doc0.page_content) > self.chunk_size:
                        break
                    # ===== Fix core: prefix match instead of exact match =====
                    src0 = doc0.metadata.get("source", "")
                    src = doc.metadata.get("source", "")
                    if src0.rsplit('_', 1)[0] == src.rsplit('_', 1)[0]:
                        docs_len += len(doc0.page_content)
                        id_set.add(l)
    id_list = sorted(list(id_set))
    id_lists = _seperate_list(id_list)
    for id_seq in id_lists:
        for idx in id_seq:
            if idx == id_seq[0]:
                _id = self.index_to_docstore_id[idx]
                doc = self.docstore.search(_id)
                doc = copy.deepcopy(doc)
            else:
                _id0 = self.index_to_docstore_id[idx]
                doc0 = self.docstore.search(_id0)
                doc.page_content += doc0.page_content
        if not isinstance(doc, Document):
            raise ValueError(f"Could not find document for id {_id}, got {doc}")
        docs.append((doc, scores[0][j]))
    return docs


class _EmbeddingFnWrapper:
    """Wrap a callable embedding_fn as a LangChain Embeddings interface to avoid reloading the model"""
    def __init__(self, embedding_fn):
        self._fn = embedding_fn

    def __call__(self, text):
        return self._fn(text)

    def embed_documents(self, texts):
        return [self._fn(t) for t in texts]

    def embed_query(self, text):
        return self._fn(text)


class MemoryBank(BaseMemoryAdapter):
    """MemoryBank: official LocalMemoryRetrieval + MemoryForgetterLoader, Ebbinghaus forgetting curve + FAISS search"""

    name = "MemoryBank"

    def __init__(self, embedding_fn=None, decay_lambda: float = 0.05, backend=None, fix_merge_bug: bool = False):
        super().__init__(embedding_fn=embedding_fn, backend=backend)
        self.decay_lambda = decay_lambda
        self.fix_merge_bug = fix_merge_bug

        # Set up langchain old import compatibility layer
        compat_path = str(Path(__file__).parent.parent / "baselines" / "langchain_compat")
        if compat_path not in sys.path:
            sys.path.insert(0, compat_path)

        # Set up MemoryBank source code path
        mb_path = str(Path(__file__).parent.parent / "baselines" / "MemoryBank-main" / "MemoryBank-main" / "memory_bank")
        if mb_path not in sys.path:
            sys.path.insert(0, mb_path)

        from memory_retrieval.forget_memory import (
            LocalMemoryRetrieval,
            MemoryForgetterLoader,
            VECTOR_SEARCH_TOP_K,
        )
        from memory_retrieval.configs.model_config import EMBEDDING_DEVICE

        self.LocalMemoryRetrieval = LocalMemoryRetrieval
        self.MemoryForgetterLoader = MemoryForgetterLoader
        self._embedding_device = EMBEDDING_DEVICE
        self._vector_search_top_k = VECTOR_SEARCH_TOP_K

        # Reuse the shared embedding_fn to avoid reloading the model
        self._embedding_wrapper = _EmbeddingFnWrapper(embedding_fn) if embedding_fn is not None else None

        self._temp_dir = tempfile.mkdtemp(prefix="memorybank_adapter_")
        self._retrieval: LocalMemoryRetrieval = None
        self._vector_store = None
        self._json_path = None
        self._user_name = "user"
        self._built = False
        print("[MemoryBank] Official LocalMemoryRetrieval ready (forgetting curve + FAISS)")

    # ------------------------------------------------------------------
    # Internal utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_date(time_str: str) -> str:
        """Extract the date part YYYY-MM-DD from a time string.
        Prefer dateutil fuzzy parsing for LOCOMO dirty timestamps,
        fall back to the first 10 characters with strptime, then return a default.
        """
        if not time_str:
            return "2000-01-01"
        # 1) dateutil fuzzy parsing (handles "4:04 pm on 20 January, 2023")
        if _dateutil_parse is not None:
            try:
                dt = _dateutil_parse(time_str, fuzzy=True)
                return dt.strftime("%Y-%m-%d")
            except Exception:
                pass
        # 2) fallback: first 10 characters YYYY-MM-DD
        if len(time_str) >= 10:
            candidate = time_str[:10]
            try:
                datetime.datetime.strptime(candidate, "%Y-%m-%d")
                return candidate
            except ValueError:
                pass
        return "2000-01-01"

    def _build_json(self) -> str:
        """Convert turns from the unified backend into the JSON format expected by MemoryBank"""
        history = {}
        # Data source: unified backend (fallback to empty list if backend is None)
        source_memories = self.backend.memories if self.backend else []
        # Clear and rebuild session mapping to prevent duplicate appending or cross-conversation contamination
        self._session_mem_map = {}
        for i, turn in enumerate(source_memories):
            session_id = turn.get("session_id", "session_0").replace("_", "-")
            if session_id not in history:
                history[session_id] = []
            # Save all turns per session so Hit@1 can match the turn containing the Ground Truth
            if session_id not in self._session_mem_map:
                self._session_mem_map[session_id] = []
            self._session_mem_map[session_id].append(turn)
            # Read LOCOMO's own timestamp so the forgetting curve actually takes effect
            recall_date = self._extract_date(turn.get("time", ""))
            history[session_id].append({
                "query": turn.get("text", ""),
                "response": "",
                "memory_id": f"{self._user_name}_{session_id}_{i}",
                "memory_strength": 1,
                "last_recall_date": recall_date,
            })

        data = {
            self._user_name: {
                "name": self._user_name,
                "history": history,
                # Create summary placeholders for each session to prevent KeyError when official forgetting-curve code calls pop
                "summary": {sid: {"content": ""} for sid in history.keys()},
            }
        }
        path = os.path.join(self._temp_dir, "memory.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return path

    def _ensure_built(self):
        """Build the FAISS index (apply forgetting curve) on first retrieval — official logic fully preserved"""
        if self._built:
            return

        source_memories = self.backend.memories if self.backend else []
        if not source_memories:
            return

        self._json_path = self._build_json()

        self._retrieval = self.LocalMemoryRetrieval()
        # Skip init_cfg (avoid loading default all-MiniLM-L6-v2) and set attributes directly
        self._retrieval.language = "en"
        self._retrieval.user = self._user_name
        self._retrieval.top_k = self._vector_search_top_k
        self._retrieval.memory_loader = None
        self._retrieval.memory_path = ""
        # Use shared embedding_fn to avoid reloading the model
        if self._embedding_wrapper is not None:
            self._retrieval.embeddings = self._embedding_wrapper
            print("[MemoryBank] Using shared embedding (no extra model load)")
        else:
            # fallback: load HuggingFaceEmbeddings independently
            from langchain.embeddings.huggingface import HuggingFaceEmbeddings
            from src.config import settings
            model_path = settings['models']['embedding_path']
            self._retrieval.embeddings = HuggingFaceEmbeddings(
                model_name=model_path,
                model_kwargs={"device": self._embedding_device}
            )
        # Use the last memory's timestamp in the backend as the current retrieval reference date
        source_memories = self.backend.memories if self.backend else []
        cur_date = self._extract_date(source_memories[-1].get("time", "")) if source_memories else datetime.date.today().strftime("%Y-%m-%d")
        vs_path, _ = self._retrieval.init_memory_vector_store(
            filepath=self._json_path,
            vs_path=os.path.join(self._temp_dir, "faiss_index"),
            user_name=self._user_name,
            cur_date=cur_date,
        )
        if vs_path:
            # Newer langchain-community requires allow_dangerous_deserialization=True
            from langchain.vectorstores import FAISS
            from memory_retrieval.forget_memory import (
                similarity_search_with_score_by_vector as _orig_sswbv,
                CHUNK_SIZE,
            )
            if self.fix_merge_bug:
                # Use fixed version: source prefix match to fix the merge logic bug
                def _compat_sswbv(self, embedding, k=4, filter=None, fetch_k=None, **kwargs):
                    return _fixed_similarity_search_with_score_by_vector(self, embedding, k)
                print("[MemoryBank] Using FIXED similarity_search_with_score_by_vector (source prefix match)")
            else:
                # Official original version (preserve reproducibility)
                def _compat_sswbv(self, embedding, k=4, filter=None, fetch_k=None, **kwargs):
                    return _orig_sswbv(self, embedding, k)
            FAISS.similarity_search_with_score_by_vector = _compat_sswbv
            self._vector_store = FAISS.load_local(
                vs_path,
                self._retrieval.embeddings,
                allow_dangerous_deserialization=True
            )
            self._vector_store.chunk_size = CHUNK_SIZE
            self._built = True
        else:
            print("[MemoryBank] Warning: failed to build vector store")

    # ------------------------------------------------------------------
    # Interface
    # ------------------------------------------------------------------

    def add_memory(self, turn: Dict) -> None:
        # Write uniformly to backend; no longer maintain an independent list
        if self.backend is not None:
            self.backend.add_memory(turn)
        self._built = False  # New memory added (via backend), index needs rebuilding

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        self._ensure_built()
        if not self._built or self._vector_store is None:
            return []

        # Update top_k (official default is VECTOR_SEARCH_TOP_K=6)
        self._retrieval.top_k = top_k

        # Use the last memory's timestamp in the backend as the current retrieval reference date
        source_memories = self.backend.memories if self.backend else []
        cur_date = self._extract_date(source_memories[-1].get("time", "")) if source_memories else datetime.date.today().strftime("%Y-%m-%d")
        date_docs, dates = self._retrieval.search_memory(
            query,
            self._vector_store,
            cur_date=cur_date,
        )

        # --- Enrich metadata ---
        # search_memory returns text already formatted by the official code (added prefixes, merged same-session),
        # so exact reverse lookup by text is impossible. Instead, parse session_id from the formatted text,
        # then look up the original memory via the _session_mem_map saved during _build_json.
        session_mem_map = getattr(self, '_session_mem_map', {})

        memories = []
        for doc_text in date_docs:
            matched_turns = []
            # Parse session_id from the officially formatted text
            # Format: "Conversation content on {session_id}:[|User|]: ..."
            if "Conversation content on " in doc_text:
                prefix = "Conversation content on "
                start = doc_text.find(prefix) + len(prefix)
                end = doc_text.find(":", start)
                if end > start:
                    sid_in_doc = doc_text[start:end]
                    # In _build_json, session_id underscores are replaced with hyphens
                    matched_turns = session_mem_map.get(sid_in_doc, [])
                    if not matched_turns:
                        matched_turns = session_mem_map.get(sid_in_doc.replace("-", "_"), [])

            # Use the first turn as the metadata representative (text/time/session_id/conversation_id)
            representative = matched_turns[0] if matched_turns else {}

            memories.append({
                "text": doc_text,
                "dates": dates,
                # Return the id list of all turns in this session so Hit@1 does not miss the Ground Truth
                "id": [m.get("id", "") for m in matched_turns] if matched_turns else representative.get("id", ""),
                "session_id": representative.get("session_id", ""),
                "time": representative.get("time", ""),
                "conversation_id": representative.get("conversation_id", ""),
            })
        return memories

    def compress(self, context: str, token_budget: int) -> str:
        """MemoryBank has no official compression mechanism; use the unified tokenizer for token-aware truncation"""
        return _token_aware_truncate(context, token_budget)

    def reset(self) -> None:
        self._retrieval = None
        self._vector_store = None
        self._json_path = None
        self._built = False
        # Clear session mapping to prevent cross-conversation contamination
        self._session_mem_map = {}
        if os.path.exists(self._temp_dir):
            try:
                shutil.rmtree(self._temp_dir)
                os.makedirs(self._temp_dir, exist_ok=True)
            except Exception as e:
                print(f"[MemoryBank] reset cleanup warning: {e}")

    def __del__(self):
        if hasattr(self, "_temp_dir") and os.path.exists(self._temp_dir):
            try:
                shutil.rmtree(self._temp_dir)
            except Exception:
                pass
