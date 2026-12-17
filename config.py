"""All tweakable settings for `simplest-ai-memory`, in one place.

Edit any value marked `# TRY THIS`, then re-run `uv run python run_all.py`
(or open `notebook.py`) to see what changes.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
EXPORTS_DIR = ROOT_DIR / "exports"

# ---------------------------------------------------------------------------
# Model & Reproducibility
# ---------------------------------------------------------------------------
# Any HuggingFace causal instruct model works here. Qwen2.5-1.5B-Instruct runs
# cleanly on a single consumer GPU (~3 GB VRAM in fp16/bf16) or CPU.
# TRY THIS: swap to "Qwen/Qwen2.5-0.5B-Instruct" or "microsoft/Phi-4-mini-instruct".
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

# TRY THIS: change SEED to verify greedy decoding stays deterministic.
SEED = 42

# ---------------------------------------------------------------------------
# Memory Harness Knobs (v3: Sticky-Note Assistant)
# ---------------------------------------------------------------------------
# How many matching sticky notes to paste into the hidden top of each new chat.
# TRY THIS: change TOP_K_NOTES to 1 (too narrow) or 10 (paste every note)
# and compare recall accuracy against prompt token count.
TOP_K_NOTES = 3

# Max new tokens generated when answering a user quiz question.
ANSWER_MAX_TOKENS = 48

# Max new tokens generated when extracting structured JSON sticky notes from a session.
EXTRACTION_MAX_TOKENS = 220

# Number of projected sessions to show linear raw-log growth vs. flat sticky-note retrieval.
# TRY THIS: add 250 or 500 to see how fast raw chat history blows past 128K tokens.
SCALING_SESSION_COUNTS = [1, 10, 50, 100, 200]
