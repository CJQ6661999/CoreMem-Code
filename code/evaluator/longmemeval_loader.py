"""
LongMemEval Multi-Session Data Loader
=====================================

Load LongMemEval multi-session data in LOCOMO generator format.

Output format:
    yield conv_id, memories, qa_pairs

Fields in memories and qa_pairs exactly match LOCOMO,
ensuring seamless integration with existing E2E/Stress pipelines.
"""

import json
from pathlib import Path
from typing import Iterator, List, Dict, Tuple


PROJECT_ROOT = Path(__file__).parent.parent


def load_longmemeval_data(
    data_path: str = None,
    question_type_filter: str = "multi-session",
) -> Iterator[Tuple[str, List[Dict], List[Dict]]]:
    """Load LongMemEval data, return generator (streaming QA items)

    Args:
        data_path: Path to data file, default: datasets/longmemeval-cleaned/longmemeval_m_cleaned.json
        question_type_filter: Only keep QA of this type (default: multi-session)

    Yields:
        (conv_id, memories, qa_pairs) — same output format as LOCOMO's load_locomo_data
    """
    if data_path is None:
        data_path = PROJECT_ROOT / "datasets" / "longmemeval-cleaned" / "longmemeval_m_cleaned.json"
    else:
        data_path = Path(data_path)

    # LongMemEval file is a standard JSON array (2.6GB); use ijson streaming to avoid memory explosion
    try:
        import ijson
    except ImportError:
        raise ImportError("ijson is required for streaming large JSON. Install: pip install ijson")

    count = 0
    with open(data_path, "rb") as f:
        for item in ijson.items(f, "item"):
            q_type = item.get("question_type", "")
            if question_type_filter and q_type != question_type_filter:
                continue

            qid = item.get("question_id", "")
            conv_id = f"lme_{qid}"

            # ---------- memories ----------
            memories = []
            haystack_sessions = item.get("haystack_sessions", [])
            haystack_dates = item.get("haystack_dates", [])
            haystack_session_ids = item.get("haystack_session_ids", [])

            # Record all memory IDs for each session_id (used for evidence)
            session_to_mem_ids = {}

            for s_idx, session in enumerate(haystack_sessions):
                session_id = haystack_session_ids[s_idx] if s_idx < len(haystack_session_ids) else f"session_{s_idx}"
                date_time = haystack_dates[s_idx] if s_idx < len(haystack_dates) else ""

                if not isinstance(session, list):
                    continue

                session_to_mem_ids[session_id] = []
                for t_idx, turn in enumerate(session):
                    role = turn.get("role", "")
                    content = turn.get("content", "")
                    # role -> speaker mapping
                    speaker = "User" if role == "user" else "Assistant" if role == "assistant" else role.capitalize()
                    mem_id = f"{session_id}_t{t_idx}"

                    mem = {
                        "id": mem_id,
                        "text": f"{speaker}: {content}",
                        "speaker": speaker,
                        "time": date_time,
                        "conversation_id": conv_id,
                        "session_id": session_id,
                    }
                    memories.append(mem)
                    session_to_mem_ids[session_id].append(mem_id)

            # ---------- QA ----------
            answer = item.get("answer", "")
            question = item.get("question", "")
            if not answer or not question:
                continue

            # evidence: expand answer_session_ids into corresponding memory ID lists
            answer_session_ids = item.get("answer_session_ids", [])
            evidence_mem_ids = []
            for sid in answer_session_ids:
                evidence_mem_ids.extend(session_to_mem_ids.get(sid, []))

            qa_pairs = [{
                "question": question,
                "answer": answer,
                "evidence": evidence_mem_ids,
                "category": 0,  # LongMemEval has no category field, uniformly set to 0
            }]

            count += 1
            yield conv_id, memories, qa_pairs

    print(f"[LongMemEval] Loaded {count} {question_type_filter} QA items")


def load_longmemeval_generator_factory(
    data_path: str = None,
    question_type_filter: str = "multi-session",
):
    """Return a reusable generator factory (same interface as LOCOMO's load_locomo_data)"""
    def _factory():
        return load_longmemeval_data(data_path, question_type_filter)
    return _factory
