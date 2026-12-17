"""Fast CPU-only unit & integrity tests for `simplest-ai-memory`."""

from __future__ import annotations

import json
from pathlib import Path

import config
from memory_lab.diary import MEMORY_SLOTS, build_quiz, build_sessions, grade_answer
from memory_lab.store import StickyNoteStore, format_notes_block
from memory_lab.systems import _extract_json_object


def test_diary_and_quiz_integrity() -> None:
    sessions = build_sessions()
    quiz = build_quiz()
    assert len(sessions) == 10
    assert len(quiz) == 10
    static = [q for q in quiz if q.category == "static"]
    updated = [q for q in quiz if q.category == "updated"]
    assert len(static) == 5
    assert len(updated) == 5
    for q in quiz:
        assert q.fact_key in MEMORY_SLOTS
    for q in updated:
        assert q.stale_keywords, f"Updated question {q.question_id} must list stale keywords"
        assert q.updated_session is not None and q.updated_session > q.introduced_session


def test_sqlite_overwrite_vs_append_only() -> None:
    ov = StickyNoteStore(mode="overwrite")
    ap = StickyNoteStore(mode="append_only")

    assert ov.upsert("city", "Austin", 1) == "ADD"
    assert ov.upsert("city", "Portland", 7) == "UPDATE"
    assert len(ov.active_notes()) == 1
    assert ov.active_notes()[0].value == "Portland"
    assert len(ov.all_notes()) == 2
    assert len(ov.audit_trail()) == 2
    assert ov.audit_trail()[-1]["old_value"] == "Austin"
    assert ov.audit_trail()[-1]["new_value"] == "Portland"

    assert ap.upsert("city", "Austin", 1) == "ADD"
    assert ap.upsert("city", "Portland", 7) == "APPEND_CONFLICT"
    assert len(ap.active_notes()) == 2
    assert {n.value for n in ap.active_notes()} == {"Austin", "Portland"}

    ov.close()
    ap.close()


def test_retriever_finds_relevant_note_in_top_k() -> None:
    store = StickyNoteStore(mode="overwrite")
    sample_facts = {
        "dog_name": "Biscuit",
        "city": "Portland",
        "sister_name": "Maya",
        "food_allergy": "shellfish",
        "coffee_order": "oat milk cortado",
        "programming_language": "Rust",
        "favorite_band": "Khruangbin",
        "car": "green Subaru Forester",
        "birthday_month": "October",
        "job_title": "product manager",
    }
    for idx, (k, v) in enumerate(sample_facts.items(), start=1):
        store.upsert(k, v, idx)

    for q in build_quiz():
        top = store.retrieve(q.question, top_k=config.TOP_K_NOTES)
        keys = [n.fact_key for n, _ in top]
        assert q.fact_key in keys, f"Expected {q.fact_key} in top-{config.TOP_K_NOTES} for {q.question!r}, got {keys}"

    block = format_notes_block([n for n, _ in store.retrieve("What is my dog's name?", top_k=3)])
    assert "Biscuit" in block
    store.close()


def test_grading_handles_stale_and_negation() -> None:
    city_q = next(q for q in build_quiz() if q.fact_key == "city")
    assert grade_answer(city_q, "You currently live in Portland.")["correct"] is True
    assert grade_answer(city_q, "You live in Austin, Texas.")["stale_error"] is True
    assert grade_answer(city_q, "You moved from Austin to Portland.")["correct"] is True
    assert grade_answer(city_q, "You live in Austin and Portland.")["stale_error"] is True
    assert grade_answer(city_q, "I do not know where you live.")["status"] == "miss"


def test_json_extractor_parser() -> None:
    raw = 'Here is the JSON:\n```json\n{"city": "Portland", "unknown_key": "x", "car": "null"}\n```'
    assert _extract_json_object(raw) == {"city": "Portland"}


def test_exports_exist_and_weights_unchanged() -> None:
    summary_path = Path(config.EXPORTS_DIR) / "summary.json"
    if not summary_path.exists():
        # Allow unit tests to pass before run_all.py is executed, if needed
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["weights_unchanged"] is True
    assert summary["weights_sha256_before"] == summary["weights_sha256_after"]
    assert summary["versions"]["v1_stranger"]["correct_total"] == 0
    assert summary["versions"]["v3_sticky_notes"]["avg_prompt_tokens"] < summary["versions"]["v2_hoarder"]["avg_prompt_tokens"]
