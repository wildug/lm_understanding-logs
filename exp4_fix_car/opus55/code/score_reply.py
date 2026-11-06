"""Experiment 4: score one reply the way GPT-6 Astra's was scored (eval/oneshot_result.json).

    python exp4_fix_car/opus55/code/score_reply.py <answer.md> <out.json> [--actor-out edited_actor.npz]
                                                   [--prompt prompt.txt] [--no-base]

1. reads the LAST ```edits block of <answer.md> and applies it to the network as shown in the prompt (edits.py);
2. with --actor-out, saves the edited actor there (harness tensor names, float64, the format of
   networks/edited_actor.npz);
3. scores the edited actor on the 256 search episodes (+ the most-likely-action episode) and the 1,024 test episodes,
   and the shown (unedited) network on the search episodes (evaluate.py);
4. writes <out.json> with the fields of eval/oneshot_result.json: edit_report, changes, search, search_text, test,
   base, note, tool_free, tool_items, usage, wall_s (the last four from the reply's run.json when it lies next to
   answer.md), plus "harness" (seeds, versions) and "detail" (env steps, wall time).
Run it with the Kinetix venv: ~/.cache/opus55_harness/venvs/kinetix/bin/python (see VALIDATION.md).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import edits  # noqa: E402

REPO = os.path.dirname(edits.EXP4)


def _rel(path: str) -> str:
    """Path relative to the repository root (absolute if outside it)."""
    p = os.path.abspath(path)
    r = os.path.relpath(p, REPO)
    return p if r.startswith("..") else r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Score an Experiment-4 reply (parse + apply edits, evaluate).")
    ap.add_argument("answer", help="the reply (answer.md)")
    ap.add_argument("out", help="result JSON to write")
    ap.add_argument("--actor-out", help="save the edited actor here (.npz); not saved if omitted")
    ap.add_argument("--prompt", default=edits.DEFAULT_PROMPT, help="the prompt with the shown weights")
    ap.add_argument("--note", default="repair", help="value of the 'note' field (default: repair)")
    ap.add_argument("--no-base", action="store_true", help="do not re-score the shown network ('base')")
    args = ap.parse_args(argv)

    t_start = time.time()
    with open(args.answer, "r", encoding="utf-8") as f:
        reply = f.read()
    shown = edits.load_shown_network(args.prompt)
    edited, rep = edits.apply_edits(reply, shown)
    ch = edits.change_report(shown, edited)
    print(f"edits {rep['applied']}/{rep['statements']} ({len(rep['errors'])} errors, block {rep['block']}, "
          f"cut off {rep['cut_off']}, tensors {rep['tensors_touched']}); changed {ch['changed']:,} of "
          f"{ch['entries']:,} ({100 * ch['frac_changed']:.2f} %)", flush=True)
    for e in rep["errors"]:
        print("  error:", e)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    npz_path = None
    if args.actor_out:
        npz_path = os.path.abspath(args.actor_out)
        os.makedirs(os.path.dirname(npz_path), exist_ok=True)
        edits.save_actor(npz_path, edited)
        print("edited actor ->", npz_path, flush=True)

    import evaluate  # imports JAX / Kinetix
    ev = evaluate.Evaluator()
    res = evaluate.evaluate_actor(edited, ev)
    base = None
    if not args.no_base:
        b = evaluate.evaluate_actor(shown, ev, test=False, verbose=False)
        base = b["search"]
        print(f"base (shown network): {base}", flush=True)

    run_json = os.path.join(os.path.dirname(os.path.abspath(args.answer)), "run.json")
    audit, wall = {}, None
    if os.path.exists(run_json):
        with open(run_json) as f:
            rj = json.load(f)
        audit = rj.get("audit", {}) or {}
        wall = rj.get("wall_s")

    out = {
        "edit_report": rep,
        "changes": ch,
        "search": res["search"],
        "search_text": res["search_text"],
        "test": res["test"],
        "base": base,
        "note": args.note,
        "tool_free": audit.get("tool_free"),
        "tool_items": audit.get("tool_items"),
        "usage": audit.get("usage"),
        "wall_s": wall,
        "harness": {**evaluate.harness_info(), "answer": _rel(args.answer), "prompt": _rel(args.prompt),
                    "edited_actor": _rel(npz_path) if npz_path else None,
                    "scoring_wall_s": round(time.time() - t_start, 1)},
        "detail": res["detail"],
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"one-shot: edits {rep['applied']}/{rep['statements']} ({len(rep['errors'])} errors, tensors "
          f"{rep['tensors_touched']}); search success {res['search']['success']:.3f}, test success "
          f"{res['test']['success']:.3f}; tool-free {audit.get('tool_free')}")
    print("->", os.path.abspath(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
