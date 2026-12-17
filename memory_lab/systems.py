"""The three memory builds (v1 Stranger, v2 Hoarder, v3 Sticky-Note Assistant)
plus an explicit v3 Append-Only ablation to isolate why overwriting stale notes matters.
"""

from __future__ import annotations

import json
import re
from typing import Any

from memory_lab.diary import MEMORY_SLOTS, ChatSession, QuizQuestion, grade_answer
from memory_lab.llm import LocalLLM
from memory_lab.store import StickyNoteStore, format_notes_block


BASE_SYSTEM_PROMPT = (
    "You are a concise personal assistant. Answer the user's question in one short sentence. "
    "If you do not know the answer from the conversation or memory notes provided, say clearly "
    "that you do not know."
)


def _is_grounded_in_text(value: str, source_text: str) -> bool:
    """Verify the extracted value actually appears in the user's own session text.

    Guards against small-LLM extractor hallucinations (memory poisoning), such as
    inventing a fake sister name or car model to fill an empty schema slot.
    """
    src = source_text.lower()
    tokens = [w for w in re.findall(r"[a-z0-9]+", value.lower()) if len(w) >= 3]
    if not tokens:
        return False
    return all(tok in src for tok in tokens)


def _extract_json_object(raw_text: str, user_text: str | None = None) -> dict[str, str]:
    """Parse a JSON object from an LLM extraction response cleanly."""
    cleaned = re.sub(r"```(?:json)?", "", raw_text).replace("```", "").strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    candidate = cleaned[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    out: dict[str, str] = {}
    for k, v in parsed.items():
        if k in MEMORY_SLOTS and isinstance(v, str) and v.strip():
            val = v.strip()
            if val.lower() in ("null", "none", "unknown", "n/a", ""):
                continue
            if user_text is not None and not _is_grounded_in_text(val, user_text):
                continue
            out[k] = val
    return out


def extract_session_facts(
    llm: LocalLLM,
    session: ChatSession,
    max_new_tokens: int = 160,
) -> tuple[dict[str, str], str, int]:
    """Ask the local LLM to extract new or updated user facts from the user's turns."""
    slot_guide = "\n".join(f'- "{k}": {desc}' for k, desc in MEMORY_SLOTS.items())
    # Read only the USER's own messages so assistant suggestions (e.g. "Try Vermont!")
    # are never mistaken for facts about the user.
    user_only = "\n".join(
        f"USER: {t.content}" for t in session.turns if t.role == "user"
    )

    system_msg = (
        "Extract personal facts the USER explicitly states about themselves in the messages below.\n"
        "Output ONLY a compact JSON object using ONLY keys from this exact list:\n"
        f"{slot_guide}\n\n"
        "Strict rules:\n"
        "- ONLY include a key if the USER directly mentions it in these messages.\n"
        "- Do NOT include keys that were not mentioned. Do NOT guess or invent values.\n"
        "- If the user says they moved, switched, traded, or corrected an old fact, output ONLY the NEW current value.\n"
        "- Copy exact short phrases from the user (1 to 4 words).\n"
        "- If none of the keys appear, output {}."
    )
    user_msg = (
        f"Session {session.session_id} ({session.date}):\n"
        f"{user_only}\n\n"
        "JSON:"
    )

    res = llm.chat(
        [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        max_new_tokens=max_new_tokens,
    )
    extracted = _extract_json_object(res.text, user_text=user_only)
    return extracted, res.text, res.prompt_tokens


def _summarize_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    static_rows = [r for r in rows if r["category"] == "static"]
    updated_rows = [r for r in rows if r["category"] == "updated"]
    correct_total = sum(1 for r in rows if r["correct"])
    correct_static = sum(1 for r in static_rows if r["correct"])
    correct_updated = sum(1 for r in updated_rows if r["correct"])
    stale_errors = sum(1 for r in updated_rows if r["stale_error"])
    avg_prompt_tokens = round(sum(r["prompt_tokens"] for r in rows) / total, 1)
    total_prompt_tokens = sum(r["prompt_tokens"] for r in rows)
    avg_latency_ms = round(sum(r["latency_ms"] for r in rows) / total, 1)

    return {
        "total_questions": total,
        "correct_total": correct_total,
        "accuracy_pct": round(100.0 * correct_total / total, 1) if total else 0.0,
        "static_correct": correct_static,
        "static_total": len(static_rows),
        "static_accuracy_pct": round(100.0 * correct_static / len(static_rows), 1) if static_rows else 0.0,
        "updated_correct": correct_updated,
        "updated_total": len(updated_rows),
        "updated_accuracy_pct": round(100.0 * correct_updated / len(updated_rows), 1) if updated_rows else 0.0,
        "stale_errors": stale_errors,
        "stale_error_pct": round(100.0 * stale_errors / len(updated_rows), 1) if updated_rows else 0.0,
        "avg_prompt_tokens": avg_prompt_tokens,
        "total_prompt_tokens": total_prompt_tokens,
        "avg_latency_ms": avg_latency_ms,
    }


def run_v1_stranger(
    llm: LocalLLM,
    quiz: list[QuizQuestion],
    answer_max_tokens: int = 48,
) -> dict[str, Any]:
    """v1: Stateless brand-new chat. Frozen weights, zero prior context."""
    rows = []
    for q in quiz:
        messages = [
            {"role": "system", "content": BASE_SYSTEM_PROMPT},
            {"role": "user", "content": q.question},
        ]
        res = llm.chat(messages, max_new_tokens=answer_max_tokens)
        grade = grade_answer(q, res.text)
        rows.append(
            {
                "question_id": q.question_id,
                "fact_key": q.fact_key,
                "category": q.category,
                "question": q.question,
                "ground_truth": q.ground_truth_label,
                "stale_value": q.stale_label,
                "answer": res.text,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "latency_ms": res.latency_ms,
                **grade,
            }
        )
    return {
        "version": "v1_stranger",
        "label": "v1: The Stranger (Stateless)",
        "summary": _summarize_results(rows),
        "results": rows,
    }


def format_raw_transcript(sessions: list[ChatSession]) -> str:
    """Format all past sessions verbatim into one giant transcript block."""
    chunks = []
    for s in sessions:
        header = f"--- Past Chat Session {s.session_id} ({s.date}: {s.title}) ---"
        body = "\n".join(
            f"{'User' if t.role == 'user' else 'Assistant'}: {t.content}"
            for t in s.turns
        )
        chunks.append(f"{header}\n{body}")
    return "\n\n".join(chunks)


def run_v2_hoarder(
    llm: LocalLLM,
    sessions: list[ChatSession],
    quiz: list[QuizQuestion],
    answer_max_tokens: int = 48,
) -> dict[str, Any]:
    """v2: Pastes every single past chat transcript verbatim into the new prompt."""
    raw_history = format_raw_transcript(sessions)
    system_prompt = (
        f"{BASE_SYSTEM_PROMPT}\n\n"
        "Here are all of the user's previous chat transcripts:\n\n"
        f"{raw_history}"
    )

    rows = []
    for q in quiz:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": q.question},
        ]
        res = llm.chat(messages, max_new_tokens=answer_max_tokens)
        grade = grade_answer(q, res.text)
        rows.append(
            {
                "question_id": q.question_id,
                "fact_key": q.fact_key,
                "category": q.category,
                "question": q.question,
                "ground_truth": q.ground_truth_label,
                "stale_value": q.stale_label,
                "answer": res.text,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "latency_ms": res.latency_ms,
                **grade,
            }
        )
    return {
        "version": "v2_hoarder",
        "label": "v2: The Hoarder (Full Transcript Replay)",
        "raw_history_chars": len(raw_history),
        "summary": _summarize_results(rows),
        "results": rows,
    }


def build_extracted_stores(
    llm: LocalLLM,
    sessions: list[ChatSession],
    extraction_max_tokens: int = 220,
) -> tuple[StickyNoteStore, StickyNoteStore, list[dict[str, Any]]]:
    """Run real LLM fact extraction across all 10 sessions once, populating both:
    - `overwrite_store` (real v3: retires stale notes on conflict)
    - `append_store` (ablation: appends notes without retiring stale facts)
    """
    overwrite_store = StickyNoteStore(mode="overwrite")
    append_store = StickyNoteStore(mode="append_only")
    extraction_log: list[dict[str, Any]] = []

    for s in sessions:
        extracted, raw_output, ext_prompt_tokens = extract_session_facts(
            llm,
            s,
            max_new_tokens=extraction_max_tokens,
        )
        actions = []
        for k, v in extracted.items():
            act_ov = overwrite_store.upsert(k, v, s.session_id)
            act_ap = append_store.upsert(k, v, s.session_id)
            actions.append(
                {
                    "fact_key": k,
                    "value": v,
                    "overwrite_action": act_ov,
                    "append_action": act_ap,
                }
            )
        extraction_log.append(
            {
                "session_id": s.session_id,
                "date": s.date,
                "title": s.title,
                "extraction_prompt_tokens": ext_prompt_tokens,
                "raw_llm_json": raw_output,
                "extracted_facts": extracted,
                "actions": actions,
            }
        )

    return overwrite_store, append_store, extraction_log


def run_sticky_note_eval(
    llm: LocalLLM,
    store: StickyNoteStore,
    quiz: list[QuizQuestion],
    version: str,
    label: str,
    top_k: int = 3,
    answer_max_tokens: int = 48,
) -> dict[str, Any]:
    """Retrieve top-K sticky notes per question and paste them into the hidden system prompt."""
    rows = []
    for q in quiz:
        retrieved = store.retrieve(q.question, top_k=top_k)
        notes_only = [n for n, _ in retrieved]
        notes_block = format_notes_block(notes_only)
        system_prompt = (
            f"{BASE_SYSTEM_PROMPT}\n\n"
            "Memory notes about this user (current facts):\n"
            f"{notes_block}"
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": q.question},
        ]
        res = llm.chat(messages, max_new_tokens=answer_max_tokens)
        grade = grade_answer(q, res.text)
        rows.append(
            {
                "question_id": q.question_id,
                "fact_key": q.fact_key,
                "category": q.category,
                "question": q.question,
                "ground_truth": q.ground_truth_label,
                "stale_value": q.stale_label,
                "retrieved_notes": [
                    {
                        "fact_key": n.fact_key,
                        "value": n.value,
                        "session_id": n.session_id,
                        "score": score,
                    }
                    for n, score in retrieved
                ],
                "injected_system_prompt": system_prompt,
                "answer": res.text,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "latency_ms": res.latency_ms,
                **grade,
            }
        )

    return {
        "version": version,
        "label": label,
        "store_mode": store.mode,
        "top_k": top_k,
        "active_note_count": len(store.active_notes()),
        "summary": _summarize_results(rows),
        "results": rows,
    }
