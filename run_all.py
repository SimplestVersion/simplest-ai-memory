"""Reproduce every experiment and JSON export for `simplest-ai-memory`.

Usage:
    uv run python run_all.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import config
from memory_lab.diary import (
    build_quiz,
    build_sessions,
    serialize_quiz,
    serialize_sessions,
)
from memory_lab.llm import LocalLLM
from memory_lab.systems import (
    build_extracted_stores,
    format_raw_transcript,
    run_sticky_note_eval,
    run_v1_stranger,
    run_v2_hoarder,
)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    t_start = time.perf_counter()
    print(f"[simplest-ai-memory] Loading {config.MODEL_ID}...")
    llm = LocalLLM(config.MODEL_ID, seed=config.SEED)
    print(
        f"[simplest-ai-memory] Device: {llm.device} ({llm.dtype_name}), "
        f"parameters: {llm.param_count:,}"
    )

    hash_before = llm.weights_fingerprint()
    print(f"[simplest-ai-memory] Weight SHA-256 BEFORE: {hash_before[:16]}...")

    sessions = build_sessions()
    quiz = build_quiz()

    # Measure per-session raw token sizes for scaling analysis
    session_token_counts = []
    for s in sessions:
        block = format_raw_transcript([s])
        tok = len(llm.tokenizer.encode(block, add_special_tokens=False))
        session_token_counts.append(
            {
                "session_id": s.session_id,
                "date": s.date,
                "title": s.title,
                "turns": len(s.turns),
                "tokens": tok,
            }
        )

    print("\n--- Running v1: The Stranger (stateless new chat) ---")
    v1 = run_v1_stranger(llm, quiz, answer_max_tokens=config.ANSWER_MAX_TOKENS)
    print(
        f"v1 accuracy: {v1['summary']['correct_total']}/{v1['summary']['total_questions']} "
        f"| avg prompt tokens: {v1['summary']['avg_prompt_tokens']}"
    )

    print("\n--- Running v2: The Hoarder (paste all 10 raw transcripts) ---")
    v2 = run_v2_hoarder(llm, sessions, quiz, answer_max_tokens=config.ANSWER_MAX_TOKENS)
    print(
        f"v2 accuracy: {v2['summary']['correct_total']}/{v2['summary']['total_questions']} "
        f"(static {v2['summary']['static_correct']}/{v2['summary']['static_total']}, "
        f"updated {v2['summary']['updated_correct']}/{v2['summary']['updated_total']}, "
        f"stale errors: {v2['summary']['stale_errors']}) "
        f"| avg prompt tokens: {v2['summary']['avg_prompt_tokens']}"
    )

    print("\n--- Extracting sticky notes from all 10 sessions into SQLite ---")
    overwrite_store, append_store, extraction_log = build_extracted_stores(
        llm,
        sessions,
        extraction_max_tokens=config.EXTRACTION_MAX_TOKENS,
    )
    print(
        f"SQLite active notes: overwrite={len(overwrite_store.active_notes())}, "
        f"append_only={len(append_store.active_notes())}"
    )

    print("\n--- Running v3a (ablation): Append-Only Sticky Notes (no overwrite) ---")
    v3_append = run_sticky_note_eval(
        llm,
        append_store,
        quiz,
        version="v3_append_only",
        label="v3a: Append-Only Notes (No Overwrite)",
        top_k=config.TOP_K_NOTES,
        answer_max_tokens=config.ANSWER_MAX_TOKENS,
    )
    print(
        f"v3_append accuracy: {v3_append['summary']['correct_total']}/{v3_append['summary']['total_questions']} "
        f"(updated {v3_append['summary']['updated_correct']}/{v3_append['summary']['updated_total']}, "
        f"stale errors: {v3_append['summary']['stale_errors']}) "
        f"| avg prompt tokens: {v3_append['summary']['avg_prompt_tokens']}"
    )

    print("\n--- Running v3: The Sticky-Note Assistant (extract + overwrite + top-K retrieve) ---")
    v3 = run_sticky_note_eval(
        llm,
        overwrite_store,
        quiz,
        version="v3_sticky_notes",
        label="v3: The Sticky-Note Assistant",
        top_k=config.TOP_K_NOTES,
        answer_max_tokens=config.ANSWER_MAX_TOKENS,
    )
    print(
        f"v3 accuracy: {v3['summary']['correct_total']}/{v3['summary']['total_questions']} "
        f"(static {v3['summary']['static_correct']}/{v3['summary']['static_total']}, "
        f"updated {v3['summary']['updated_correct']}/{v3['summary']['updated_total']}, "
        f"stale errors: {v3['summary']['stale_errors']}) "
        f"| avg prompt tokens: {v3['summary']['avg_prompt_tokens']}"
    )

    # Snapshot automated SQLite state BEFORE the manual 'Manage Memory' edit demo
    automated_overwrite_snapshot = {
        "active_notes": [
            {
                "id": n.note_id,
                "fact_key": n.fact_key,
                "value": n.value,
                "session_id": n.session_id,
            }
            for n in overwrite_store.active_notes()
        ],
        "all_notes": [
            {
                "id": n.note_id,
                "fact_key": n.fact_key,
                "value": n.value,
                "session_id": n.session_id,
                "active": n.active,
            }
            for n in overwrite_store.all_notes()
        ],
        "audit_log": overwrite_store.audit_trail(),
    }

    # Demonstrate "Manage Memory": editing the single wrong sticky note in SQLite
    # immediately fixes the model's answer with zero weight updates.
    print("\n--- Simulating 'Manage Memory' edit (fixing 1 SQLite row: peanuts -> shellfish) ---")
    allergy_q = next(q for q in quiz if q.fact_key == "food_allergy")
    before_edit_row = next(r for r in v3["results"] if r["fact_key"] == "food_allergy")
    overwrite_store.upsert("food_allergy", "shellfish", session_id=10)
    after_edit_eval = run_sticky_note_eval(
        llm,
        overwrite_store,
        [allergy_q],
        version="v3_manual_edit_check",
        label="v3 after 1-row Manage Memory edit",
        top_k=config.TOP_K_NOTES,
        answer_max_tokens=config.ANSWER_MAX_TOKENS,
    )
    after_edit_row = after_edit_eval["results"][0]
    manage_memory_demo = {
        "fact_key": "food_allergy",
        "question": allergy_q.question,
        "before_note": before_edit_row["retrieved_notes"][0]["value"],
        "before_answer": before_edit_row["answer"],
        "before_correct": before_edit_row["correct"],
        "after_note": after_edit_row["retrieved_notes"][0]["value"],
        "after_answer": after_edit_row["answer"],
        "after_correct": after_edit_row["correct"],
        "prompt_tokens": after_edit_row["prompt_tokens"],
    }
    print(
        f"Manage Memory check: {manage_memory_demo['before_answer']!r} -> "
        f"{manage_memory_demo['after_answer']!r} (correct={manage_memory_demo['after_correct']})"
    )

    hash_after = llm.weights_fingerprint()
    weights_unchanged = hash_before == hash_after
    print(f"\n[simplest-ai-memory] Weight SHA-256 AFTER:  {hash_after[:16]}...")
    print(f"[simplest-ai-memory] Weights identical: {weights_unchanged}")

    # Scaling curve: measured average tokens/session * N vs constant top-K sticky-note prompt
    avg_tokens_per_session = sum(s["tokens"] for s in session_token_counts) / len(session_token_counts)
    base_overhead = v1["summary"]["avg_prompt_tokens"]
    v3_avg_tokens = v3["summary"]["avg_prompt_tokens"]
    scaling_rows = []
    for n_sess in config.SCALING_SESSION_COUNTS:
        hoarder_tokens = round(base_overhead + avg_tokens_per_session * n_sess)
        sticky_tokens = round(v3_avg_tokens)
        scaling_rows.append(
            {
                "sessions": n_sess,
                "hoarder_prompt_tokens": hoarder_tokens,
                "sticky_prompt_tokens": sticky_tokens,
                "ratio": round(hoarder_tokens / sticky_tokens, 1),
                "exceeds_32k_window": hoarder_tokens > 32768,
            }
        )

    token_reduction_pct = round(
        100.0 * (1.0 - v3["summary"]["avg_prompt_tokens"] / v2["summary"]["avg_prompt_tokens"]),
        1,
    )
    token_ratio_v2_to_v3 = round(
        v2["summary"]["avg_prompt_tokens"] / v3["summary"]["avg_prompt_tokens"],
        1,
    )

    summary_payload = {
        "model_id": config.MODEL_ID,
        "seed": config.SEED,
        "device": llm.device,
        "dtype": llm.dtype_name,
        "param_count": llm.param_count,
        "top_k_notes": config.TOP_K_NOTES,
        "session_count": len(sessions),
        "quiz_count": len(quiz),
        "weights_sha256_before": hash_before,
        "weights_sha256_after": hash_after,
        "weights_unchanged": weights_unchanged,
        "avg_tokens_per_session": round(avg_tokens_per_session, 1),
        "token_reduction_v2_to_v3_pct": token_reduction_pct,
        "token_ratio_v2_to_v3": token_ratio_v2_to_v3,
        "elapsed_seconds": round(time.perf_counter() - t_start, 1),
        "manage_memory_demo": manage_memory_demo,
        "versions": {
            "v1_stranger": v1["summary"],
            "v2_hoarder": v2["summary"],
            "v3_append_only": v3_append["summary"],
            "v3_sticky_notes": v3["summary"],
        },
    }

    memory_store_payload = {
        "extraction_log": extraction_log,
        "overwrite_store": automated_overwrite_snapshot,
        "manage_memory_demo": manage_memory_demo,
        "append_store": {
            "active_notes": [
                {
                    "id": n.note_id,
                    "fact_key": n.fact_key,
                    "value": n.value,
                    "session_id": n.session_id,
                }
                for n in append_store.active_notes()
            ],
            "audit_log": append_store.audit_trail(),
        },
    }

    write_json(config.EXPORTS_DIR / "summary.json", summary_payload)
    write_json(
        config.EXPORTS_DIR / "sessions.json",
        {
            "sessions": serialize_sessions(sessions),
            "session_tokens": session_token_counts,
            "quiz": serialize_quiz(quiz),
        },
    )
    write_json(
        config.EXPORTS_DIR / "quiz_results.json",
        {
            "v1_stranger": v1,
            "v2_hoarder": v2,
            "v3_append_only": v3_append,
            "v3_sticky_notes": v3,
        },
    )
    write_json(config.EXPORTS_DIR / "memory_store.json", memory_store_payload)
    write_json(
        config.EXPORTS_DIR / "scaling_projection.json",
        {
            "avg_tokens_per_session": round(avg_tokens_per_session, 1),
            "base_prompt_tokens": base_overhead,
            "sticky_prompt_tokens": round(v3_avg_tokens, 1),
            "rows": scaling_rows,
        },
    )

    overwrite_store.close()
    append_store.close()
    print(f"\n[simplest-ai-memory] Wrote exports to {config.EXPORTS_DIR} in {summary_payload['elapsed_seconds']}s.")


if __name__ == "__main__":
    main()
