# Simplest AI Memory

Companion code, frozen experiment exports, and interactive marimo notebook for **Simplest Version** — showing how chat apps "remember" you across separate conversations without changing a single neural network weight.

## What this repo proves

Every version runs the exact same frozen local model (`Qwen/Qwen2.5-1.5B-Instruct`, 1.54B parameters, deterministic greedy decoding) across a 10-session personal diary containing **5 static facts** (dog's name, sister's name, coffee order, favorite band, birthday month) and **5 updated facts** (moved cities, corrected food allergy, switched programming language, traded cars, new job title):

1. **Frozen-weight check:** We hash every parameter tensor with SHA-256 before and after all 10 sessions and quizzes. Zero bytes change.
2. **v1 — The Stranger (Stateless):** Opens a fresh chat with zero prior context (`0/10` recall; confidently guesses `"Python."` for a language it was never told).
3. **v2 — The Hoarder (Full Transcript Replay):** Pastes all 10 raw chats verbatim into every new prompt (~2,002 prompt tokens per question, 20,024 tokens across 10 questions) and still trips on **3 of 5** updated facts (`peanuts`, `JavaScript`, `silver Honda Civic`).
4. **v3a — Append-Only Sticky Notes (Ablation):** Extracts short notes into SQLite and retrieves top-3, but *never overwrites* stale rows — causing conflicting pairs (`city: Austin` + `city: Portland`) and scoring only `1/5` on updated facts (`6/10` overall).
5. **v3 — The Sticky-Note Assistant:** Extracts grounded facts into SQLite, explicitly overwrites stale rows with an audit trail, and pastes only the top-3 matching notes into the hidden top of the system prompt (`9/10` automated recall at ~80.3 avg prompt tokens — **96% fewer tokens** than v2).
6. **The "Manage Memory" check:** Our 1.5B extractor makes one real, honest mistake in Session 8 (misreading *"NOT allergic to peanuts anymore; my real food allergy is shellfish"* and keeping `peanuts`). Editing that single SQLite row flips the reply to `shellfish` instantly — still with zero weight changes.

## Quick start

```bash
# Open the interactive marimo notebook immediately (loads saved exports/)
uv run marimo edit notebook.py

# Run the fast CPU unit tests
uv run pytest

# Re-run the full local LLM experiment from scratch (~30s on an RTX 4060 Ti, or CPU)
uv run python run_all.py
```

## Tinker with the knobs

All tweakable parameters live in [`config.py`](config.py):

- `MODEL_ID` — swap in any HuggingFace causal instruct model (e.g., `Qwen/Qwen2.5-0.5B-Instruct` or `microsoft/Phi-4-mini-instruct`)
- `TOP_K_NOTES` — change how many retrieved sticky notes are injected into each new chat (default: `3`)
- `SCALING_SESSION_COUNTS` — project how fast raw transcript replay blows past a 32K context window compared to constant sticky-note retrieval

## Project layout

- `config.py` — single file collecting every experiment knob
- `memory_lab/diary.py` — 10-session synthetic diary, 10-question quiz, and deterministic grader
- `memory_lab/llm.py` — thin local HuggingFace wrapper + full-model SHA-256 weight fingerprint
- `memory_lab/store.py` — SQLite sticky-note database (`overwrite` and `append_only` modes) + TF-IDF retriever
- `memory_lab/systems.py` — v1, v2, v3a, and v3 implementations
- `run_all.py` — end-to-end reproduction script writing `exports/*.json`
- `notebook.py` — interactive marimo walkthrough
- `exports/` — frozen JSON traces from the video's exact run
- `tests/` — fast unit and integrity tests

## License

MIT — see [`LICENSE`](LICENSE).
