import marimo

__generated_with = "0.19.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt

    exports_dir = Path(__file__).resolve().parent / "exports"
    summary = json.loads((exports_dir / "summary.json").read_text(encoding="utf-8"))
    sessions_data = json.loads((exports_dir / "sessions.json").read_text(encoding="utf-8"))
    quiz_data = json.loads((exports_dir / "quiz_results.json").read_text(encoding="utf-8"))
    store_data = json.loads((exports_dir / "memory_store.json").read_text(encoding="utf-8"))
    scaling_data = json.loads((exports_dir / "scaling_projection.json").read_text(encoding="utf-8"))
    return (
        json,
        mo,
        plt,
        quiz_data,
        scaling_data,
        sessions_data,
        store_data,
        summary,
    )


@app.cell
def _(mo, summary):
    v1 = summary["versions"]["v1_stranger"]
    v2 = summary["versions"]["v2_hoarder"]
    v3a = summary["versions"]["v3_append_only"]
    v3 = summary["versions"]["v3_sticky_notes"]
    mo.md(
        f"""
        # Simplest AI Memory

        When you open a brand-new chat and an AI still knows your dog's name, did it retrain its brain on you?
        **No.** Across all 10 sessions and every quiz in this repo, the local model (`{summary['model_id']}`,
        `{summary['param_count']:,}` parameters) had an **identical SHA-256 weight fingerprint** before and after:

        - Before: `{summary['weights_sha256_before'][:16]}...`
        - After:  `{summary['weights_sha256_after'][:16]}...` (`weights_unchanged = {summary['weights_unchanged']}`)

        Instead of changing weights, AI memory is an external **sticky-note loop** wrapped around a frozen model:
        extract compact notes, overwrite stale facts in a database, and paste only the relevant notes into the hidden top of each new prompt.

        | Version | Overall | Static (5) | Updated (5) | Stale Errors | Avg Prompt Tokens |
        |---|---:|---:|---:|---:|---:|
        | **v1: The Stranger** (stateless) | {v1['correct_total']}/10 ({v1['accuracy_pct']}%) | {v1['static_correct']}/5 | {v1['updated_correct']}/5 | {v1['stale_errors']} | {v1['avg_prompt_tokens']} |
        | **v2: The Hoarder** (all raw chats) | {v2['correct_total']}/10 ({v2['accuracy_pct']}%) | {v2['static_correct']}/5 | {v2['updated_correct']}/5 | {v2['stale_errors']} | {v2['avg_prompt_tokens']} |
        | **v3a: Append-Only Notes** (no overwrite) | {v3a['correct_total']}/10 ({v3a['accuracy_pct']}%) | {v3a['static_correct']}/5 | {v3a['updated_correct']}/5 | {v3a['stale_errors']} | {v3a['avg_prompt_tokens']} |
        | **v3: Sticky-Note Assistant** (overwrite + top-{summary['top_k_notes']}) | {v3['correct_total']}/10 ({v3['accuracy_pct']}%) | {v3['static_correct']}/5 | {v3['updated_correct']}/5 | {v3['stale_errors']} | {v3['avg_prompt_tokens']} |
        """
    )
    return


@app.cell
def _(mo, plt, scaling_data, summary):
    versions = ["v1\nStranger", "v2\nHoarder", "v3a\nAppend-Only", "v3\nSticky Notes"]
    vkeys = ["v1_stranger", "v2_hoarder", "v3_append_only", "v3_sticky_notes"]
    accs = [summary["versions"][k]["accuracy_pct"] for k in vkeys]
    toks = [summary["versions"][k]["avg_prompt_tokens"] for k in vkeys]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 3.8))
    colors = ["#E63946", "#FFD23F", "#9AA0A6", "#06D6A0"]

    ax1.bar(versions, accs, color=colors, edgecolor="#111111", linewidth=1.6)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Recall Accuracy (%)")
    ax1.set_title("10-Question Quiz Accuracy")
    for i, val in enumerate(accs):
        ax1.text(i, val + 3, f"{val:.0f}%", ha="center", fontweight="bold")

    ax2.bar(versions, toks, color=colors, edgecolor="#111111", linewidth=1.6)
    ax2.set_ylabel("Avg Prompt Tokens / Query")
    ax2.set_title("Prompt Size per New Question")
    for i, val in enumerate(toks):
        ax2.text(i, val + 45, f"{val:.0f}", ha="center", fontweight="bold")

    xs = [r["sessions"] for r in scaling_data["rows"]]
    hoarder_y = [r["hoarder_prompt_tokens"] for r in scaling_data["rows"]]
    sticky_y = [r["sticky_prompt_tokens"] for r in scaling_data["rows"]]
    ax3.plot(xs, hoarder_y, marker="o", color="#E63946", linewidth=2.5, label="v2 Hoarder (raw chats)")
    ax3.plot(xs, sticky_y, marker="s", color="#06D6A0", linewidth=2.5, label="v3 Sticky Notes (top-K)")
    ax3.axhline(32768, color="#111111", linestyle="--", linewidth=1.2, label="32K window")
    ax3.set_xlabel("Past Chat Sessions")
    ax3.set_ylabel("Prompt Tokens")
    ax3.set_title("Scaling Beyond 10 Sessions")
    ax3.legend(fontsize=8)

    plt.tight_layout()
    mo.vstack([mo.md("## Scoreboard & Token Scaling"), fig])
    return


@app.cell
def _(mo):
    version_picker = mo.ui.dropdown(
        options={
            "v1: The Stranger (Stateless)": "v1_stranger",
            "v2: The Hoarder (Full Transcript Replay)": "v2_hoarder",
            "v3a: Append-Only Notes (No Overwrite)": "v3_append_only",
            "v3: The Sticky-Note Assistant": "v3_sticky_notes",
        },
        value="v3: The Sticky-Note Assistant",
        label="Inspect quiz answers for:",
    )
    version_picker
    return (version_picker,)


@app.cell
def _(mo, quiz_data, version_picker):
    selected = quiz_data[version_picker.value]
    rows_md = [
        "| # | Category | Question | Truth | Model Answer | Status | Tokens |",
        "|---|---|---|---|---|---|---:|",
    ]
    for r in selected["results"]:
        badge = "PASS" if r["correct"] else r["status"].upper()
        ans = r["answer"].replace("|", "/").replace("\n", " ")
        rows_md.append(
            f"| `{r['question_id']}` | {r['category']} | {r['question']} | {r['ground_truth']} | {ans} | **{badge}** | {r['prompt_tokens']} |"
        )
    mo.md("\n".join(rows_md))
    return


@app.cell
def _(mo, store_data):
    demo = store_data["manage_memory_demo"]
    audit_lines = [
        "| Session | Action | Key | Old Value | New Value |",
        "|---:|---|---|---|---|",
    ]
    for row in store_data["overwrite_store"]["audit_log"]:
        audit_lines.append(
            f"| {row['session_id']} | `{row['action']}` | `{row['fact_key']}` | {row['old_value'] or '—'} | **{row['new_value']}** |"
        )
    mo.md(
        f"""
        ## Inside the SQLite Sticky-Note Store (`audit_log`)

        Every time the user's life changes (moving from Austin to Portland, switching from JavaScript to Rust,
        trading a Honda Civic for a Subaru Forester, getting promoted to Product Manager), `v3` retires the old row
        and writes the current value.

        {chr(10).join(audit_lines)}

        ### Why real apps have a "Manage Memory" screen
        Even with overwrite enabled, the note-taker itself is a small LLM. In Session 8, the user wrote
        *"I am NOT allergic to peanuts at all anymore; my real food allergy is shellfish"*, and our 1.5B extractor
        still kept `peanuts` on the sticky note! Editing that single SQLite row (`peanuts` -> `shellfish`) flips
        the answer instantly with **zero weight changes**:

        - **Before edit (`{demo['before_note']}`):** `{demo['before_answer']}`
        - **After 1-row SQLite edit (`{demo['after_note']}`):** `{demo['after_answer']}`
        """
    )
    return


@app.cell
def _(mo, sessions_data):
    session_slider = mo.ui.slider(
        start=1,
        stop=len(sessions_data["sessions"]),
        value=8,
        label="Browse synthetic diary session:",
    )
    session_slider
    return (session_slider,)


@app.cell
def _(mo, session_slider, sessions_data):
    s = sessions_data["sessions"][session_slider.value - 1]
    tok_info = sessions_data["session_tokens"][session_slider.value - 1]
    lines = [f"### Session {s['session_id']} ({s['date']}): {s['title']} — `{tok_info['tokens']}` tokens\n"]
    for t in s["turns"]:
        speaker = "**User**" if t["role"] == "user" else "**Assistant**"
        lines.append(f"- {speaker}: {t['content']}")
    mo.md("\n".join(lines))
    return


if __name__ == "__main__":
    app.run()
