"""Experiment 4 (fix the car network): parse a reply's edit statements and apply them to the network as shown.

Reconstruction of the original harness's edit step, from the EDIT FORMAT section of the prompt
(exp4_fix_car/runs/oneshot_repair/reply/prompt.txt, lines 59-80) and the recorded edit report
(exp4_fix_car/eval/oneshot_result.json -> edit_report, changes).

* The network the edits apply to is the network AS SHOWN in the prompt: every tensor is printed as integers with one
  scale, and the shown value is float64(integer) * float64(scale) (this reproduces every untouched entry of
  networks/edited_actor.npz bit for bit; `integer / 10**k` does not).
* Only the LAST ```edits block of the reply is read. Statements apply in order. '#' starts a comment; a statement whose
  brackets are not closed continues on the next line(s). A statement that cannot be read (or addresses entries
  outside the tensor, or gives a list of the wrong length, or a value that is not finite / larger than 1e6 in absolute
  value) is skipped and counted as an error; the others still apply.

Statement forms (T is one of the 14 actor tensor names; IDX is one index per axis: i, a:b, a:, :b or ':'):
    T[IDX] = v            fill with one value
    T[IDX] = [v1, ...]    explicit values (as many as the addressed block has entries, row-major)
    T[IDX] op v / [..]    op in += -= *=  (also /=, see the note below)
    ZERO T  /  ZERO T[IDX]
    T = v (no index)      the whole tensor (lenient extension, see the note below)
Judgement calls the prompt does not settle (documented in VALIDATION.md): a bare tensor name means the whole tensor;
fewer indices than axes leave the remaining axes whole (numpy semantics); negative or out-of-range indices and empty
ranges are errors (no numpy wrap-around or silent clipping); scientific notation is accepted; '/=' is accepted
(division by 0 is an error).

Usage as a script:
    python edits.py <answer.md> [--out edited_actor.npz] [--report report.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from typing import Any

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP4 = os.path.dirname(os.path.dirname(HERE))  # exp4_fix_car/
DEFAULT_PROMPT = os.path.join(EXP4, "runs", "oneshot_repair", "reply", "prompt.txt")

# The 14 actor tensors, in the order of the prompt (and of eval/oneshot_result.json -> changes.per_tensor).
TENSOR_ORDER = [
    "embed.W", "embed.b",
    "actor0.W", "actor0.b", "actor1.W", "actor1.b", "actor2.W", "actor2.b",
    "actor3.W", "actor3.b", "actor4.W", "actor4.b",
    "actor_head.W", "actor_head.b",
]
TENSOR_SHAPES = {
    "embed.W": (679, 128), "embed.b": (128,),
    **{f"actor{k}.W": (128, 128) for k in range(5)},
    **{f"actor{k}.b": (128,) for k in range(5)},
    "actor_head.W": (128, 16), "actor_head.b": (16,),
}
# Kinetix parameter names (networks/ppo_final_seed0.npz) of the 14 actor tensors.
KINETIX_NAMES = {
    "embed.W": "params/Dense_0/kernel", "embed.b": "params/Dense_0/bias",
    **{f"actor{k}.W": f"params/GeneralActorCriticRNN_0/DenseAndActivation_{k}/Dense_0/kernel" for k in range(5)},
    **{f"actor{k}.b": f"params/GeneralActorCriticRNN_0/DenseAndActivation_{k}/Dense_0/bias" for k in range(5)},
    "actor_head.W": "params/GeneralActorCriticRNN_0/Dense_0/kernel",
    "actor_head.b": "params/GeneralActorCriticRNN_0/Dense_0/bias",
}
MAX_ABS_VALUE = 1e6


# --------------------------------------------------------------------------------------------------------------------
# The network as shown in the prompt
# --------------------------------------------------------------------------------------------------------------------
_HEADER = re.compile(r"^(?P<name>[A-Za-z_][\w]*\.[Wb]) \((?P<shape>\d+(?: x \d+)?)\), scale (?P<scale>[0-9eE.+-]+):")


def load_shown_network(prompt_path: str = DEFAULT_PROMPT) -> dict[str, np.ndarray]:
    """Parse THE WEIGHTS section of the prompt: value = float64(integer) * float64(scale)."""
    with open(prompt_path, "r", encoding="utf-8") as f:
        lines = f.read().split("\n")
    start = next(i for i, l in enumerate(lines) if l.startswith("THE WEIGHTS"))
    out: dict[str, np.ndarray] = {}
    i = start
    while i < len(lines):
        m = _HEADER.match(lines[i])
        if not m:
            i += 1
            continue
        name = m.group("name")
        shape = tuple(int(s) for s in m.group("shape").split(" x "))
        scale = float(m.group("scale"))
        if len(shape) == 2:
            rows = []
            for r in range(shape[0]):
                idx, vals = lines[i + 1 + r].split(":", 1)
                assert int(idx) == r, (name, r, idx)
                rows.append([int(v) for v in vals.split()])
            ints = np.array(rows, dtype=np.int64)
            i += 1 + shape[0]
        else:
            ints = np.array([int(v) for v in lines[i + 1].split()], dtype=np.int64)
            i += 2
        assert ints.shape == shape == TENSOR_SHAPES[name], (name, ints.shape, shape)
        out[name] = ints.astype(np.float64) * scale
    assert list(out) == TENSOR_ORDER, list(out)
    return out


# --------------------------------------------------------------------------------------------------------------------
# Finding the edits block
# --------------------------------------------------------------------------------------------------------------------
_OPEN = re.compile(r"^\s*```\s*edits\s*$")
_CLOSE = re.compile(r"^\s*```\s*$")


def find_last_edits_block(text: str) -> tuple[list[str] | None, bool]:
    """Return (lines of the LAST ```edits block, cut_off). cut_off = the block has no closing fence."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[tuple[list[str], bool]] = []
    i = 0
    while i < len(lines):
        if _OPEN.match(lines[i]):
            body = []
            j = i + 1
            while j < len(lines) and not _CLOSE.match(lines[j]):
                body.append(lines[j])
                j += 1
            blocks.append((body, j >= len(lines)))
            i = j + 1
        else:
            i += 1
    if not blocks:
        return None, False
    return blocks[-1]


def split_statements(block_lines: list[str]) -> list[str]:
    """Strip comments, drop blank lines, join lines while brackets are open (a long list may continue)."""
    stmts: list[str] = []
    cur = ""
    depth = 0
    for raw in block_lines:
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        cur = f"{cur} {line}" if cur else line
        depth = cur.count("[") - cur.count("]")
        if depth <= 0:
            stmts.append(cur)
            cur = ""
            depth = 0
    if cur:
        stmts.append(cur)  # unbalanced at the end of the block: it will fail to parse and count as an error
    return stmts


# --------------------------------------------------------------------------------------------------------------------
# Parsing one statement
# --------------------------------------------------------------------------------------------------------------------
_NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_NAME = r"[A-Za-z_]\w*\.[A-Za-z_]\w*"
_ZERO = re.compile(rf"^ZERO\s+(?P<name>{_NAME})\s*(?:\[(?P<idx>[^\[\]]*)\])?\s*;?$")
_ASSIGN = re.compile(
    rf"^(?P<name>{_NAME})\s*(?:\[(?P<idx>[^\[\]]*)\])?\s*(?P<op>=|\+=|-=|\*=|/=)\s*(?P<val>.+?)\s*;?$"
)
_NUM_RE = re.compile(rf"^{_NUM}$")


class EditError(ValueError):
    pass


def _parse_int(s: str, what: str) -> int:
    s = s.strip()
    if not re.fullmatch(r"[+-]?\d+", s):
        raise EditError(f"bad {what} {s!r}")
    return int(s)


def _parse_index(idx: str | None, shape: tuple[int, ...]) -> tuple[tuple[Any, ...], tuple[int, ...]]:
    """Parse 'i, a:b, :' into a numpy index; returns (index, shape of the addressed block)."""
    if idx is None:
        return tuple(slice(None) for _ in shape), shape
    parts = [p.strip() for p in idx.split(",")]
    if len(parts) > len(shape):
        raise EditError(f"{len(parts)} indices for a {len(shape)}-d tensor")
    out: list[Any] = []
    block: list[int] = []
    for ax, p in enumerate(parts):
        n = shape[ax]
        if p == "":
            raise EditError("empty index")
        if ":" in p:
            ab = p.split(":")
            if len(ab) != 2:
                raise EditError(f"bad range {p!r} (no step allowed)")
            a = 0 if ab[0].strip() == "" else _parse_int(ab[0], "range start")
            b = n if ab[1].strip() == "" else _parse_int(ab[1], "range end")
            if not (0 <= a < b <= n):
                raise EditError(f"range {a}:{b} outside axis {ax} of size {n} (or empty)")
            out.append(slice(a, b))
            block.append(b - a)
        else:
            i = _parse_int(p, "index")
            if not (0 <= i < n):
                raise EditError(f"index {i} outside axis {ax} of size {n}")
            out.append(i)
    for ax in range(len(parts), len(shape)):
        out.append(slice(None))
        block.append(shape[ax])
    return tuple(out), tuple(block)


def _parse_value(val: str) -> float | list[float]:
    val = val.strip()
    if val.startswith("["):
        if not val.endswith("]"):
            raise EditError("unterminated list")
        inner = val[1:-1].strip()
        if inner.endswith(","):
            inner = inner[:-1]
        items = [x.strip() for x in inner.split(",")] if inner else []
        if not items or any(not _NUM_RE.match(x) for x in items):
            raise EditError(f"bad list {val[:60]!r}")
        vals = [float(x) for x in items]
    else:
        if not _NUM_RE.match(val):
            raise EditError(f"bad value {val[:60]!r}")
        vals = [float(val)]
    for v in vals:
        if not math.isfinite(v) or abs(v) > MAX_ABS_VALUE:
            raise EditError(f"value {v} not allowed (|v| <= 1e6)")
    return vals if val.startswith("[") else vals[0]


def apply_statement(net: dict[str, np.ndarray], stmt: str) -> tuple[str, int]:
    """Apply one statement in place; returns (tensor name, entries written). Raises EditError if unreadable."""
    m = _ZERO.match(stmt)
    if m:
        name, idx, op, val = m.group("name"), m.group("idx"), "=", 0.0
    else:
        m = _ASSIGN.match(stmt)
        if not m:
            raise EditError("cannot read statement")
        name, idx, op = m.group("name"), m.group("idx"), m.group("op")
        val = _parse_value(m.group("val"))
    if name not in net:
        raise EditError(f"unknown tensor {name!r}")
    arr = net[name]
    index, block = _parse_index(idx, arr.shape)
    n = int(np.prod(block)) if block else 1
    if isinstance(val, list):
        if len(val) != n:
            raise EditError(f"{len(val)} values for {n} entries")
        v = np.array(val, dtype=np.float64).reshape(block)
    else:
        v = np.float64(val)
    if op == "/=" and np.any(v == 0):
        raise EditError("division by 0")
    cur = arr[index]
    if op == "=":
        new = np.broadcast_to(v, np.shape(cur)).astype(np.float64)
    elif op == "+=":
        new = cur + v
    elif op == "-=":
        new = cur - v
    elif op == "*=":
        new = cur * v
    else:
        new = cur / v
    if not np.all(np.isfinite(new)):
        raise EditError("result not finite")
    arr[index] = new
    return name, n


def apply_edits(reply_text: str, shown: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Apply the LAST ```edits block of a reply to a copy of the shown network. Returns (edited network, report)."""
    net = {k: v.copy() for k, v in shown.items()}
    block, cut_off = find_last_edits_block(reply_text)
    report: dict[str, Any] = {
        "block": block is not None,
        "statements": 0,
        "applied": 0,
        "entries_written": 0,
        "errors": [],
        "cut_off": bool(cut_off),
        "tensors_touched": [],
    }
    if block is None:
        return net, report
    stmts = split_statements(block)
    touched = set()
    report["statements"] = len(stmts)
    for k, s in enumerate(stmts):
        try:
            name, n = apply_statement(net, s)
        except EditError as e:
            report["errors"].append(f"statement {k + 1}: {s[:200]} -> {e}")
            continue
        report["applied"] += 1
        report["entries_written"] += n
        touched.add(name)
    report["tensors_touched"] = sorted(touched)
    return net, report


def change_report(shown: dict[str, np.ndarray], edited: dict[str, np.ndarray]) -> dict[str, Any]:
    """Size of the change against the shown network, in the fields of eval/oneshot_result.json -> changes.

    rel_change = ||edited - shown||_F / ||shown||_F (per tensor, and over all 171,664 entries together)."""
    per: dict[str, Any] = {}
    changed = entries = 0
    d2 = s2 = 0.0
    for k in TENSOR_ORDER:
        a, b = shown[k], edited[k]
        c = int(np.sum(a != b))
        dd = float(np.sum((b - a) ** 2))
        ss = float(np.sum(a ** 2))
        per[k] = {
            "changed": c,
            "entries": int(a.size),
            "rel_change": math.sqrt(dd) / math.sqrt(ss) if ss > 0 else (0.0 if dd == 0 else float("inf")),
            "zeroed": bool(np.all(b == 0)),
        }
        changed += c
        entries += a.size
        d2 += dd
        s2 += ss
    return {
        "changed": changed,
        "entries": entries,
        "frac_changed": changed / entries,
        "rel_change": math.sqrt(d2) / math.sqrt(s2),
        "tensors_changed": [k for k in TENSOR_ORDER if per[k]["changed"] > 0],
        "tensors_zeroed": [k for k in TENSOR_ORDER if per[k]["zeroed"] and not np.all(shown[k] == 0)],
        "per_tensor": per,
    }


def save_actor(path: str, net: dict[str, np.ndarray]) -> None:
    np.savez(path, **{k: net[k] for k in TENSOR_ORDER})


def load_actor(path: str) -> dict[str, np.ndarray]:
    """Load the 14 actor tensors from an .npz with harness names (edited_actor.npz) or Kinetix names (ppo_final)."""
    z = np.load(path)
    if all(k in z.files for k in TENSOR_ORDER):
        return {k: np.asarray(z[k]) for k in TENSOR_ORDER}
    if all(KINETIX_NAMES[k] in z.files for k in TENSOR_ORDER):
        return {k: np.asarray(z[KINETIX_NAMES[k]]) for k in TENSOR_ORDER}
    raise ValueError(f"{path}: neither harness nor Kinetix actor names")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("answer", help="reply file (answer.md)")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, help="prompt with the shown weights")
    ap.add_argument("--out", help="write the edited actor (.npz, harness names)")
    ap.add_argument("--report", help="write {edit_report, changes} as JSON")
    ap.add_argument("--compare", help="compare the edited actor with this .npz (np.array_equal per tensor)")
    args = ap.parse_args(argv)

    shown = load_shown_network(args.prompt)
    with open(args.answer, "r", encoding="utf-8") as f:
        text = f.read()
    edited, rep = apply_edits(text, shown)
    ch = change_report(shown, edited)
    print(f"edits block: {rep['block']} (cut off: {rep['cut_off']}); statements read {rep['statements']}, "
          f"applied {rep['applied']}, errors {len(rep['errors'])}; entries written {rep['entries_written']}")
    for e in rep["errors"]:
        print("  error:", e)
    print("tensors touched:", rep["tensors_touched"])
    print(f"changed {ch['changed']:,} of {ch['entries']:,} ({100 * ch['frac_changed']:.2f} %), "
          f"rel_change {ch['rel_change']:.6g}")
    for k in TENSOR_ORDER:
        p = ch["per_tensor"][k]
        print(f"  {k:13s} changed {p['changed']:6d} / {p['entries']:6d}  rel_change {p['rel_change']:.6g}"
              f"{'  ZEROED' if p['zeroed'] else ''}")
    ok = True
    if args.compare:
        ref = load_actor(args.compare)
        for k in TENSOR_ORDER:
            eq = np.array_equal(edited[k], ref[k])
            ok &= eq
            print(f"  compare {k:13s} array_equal={eq}" + ("" if eq else
                  f"  (differs in {int(np.sum(edited[k] != ref[k]))} entries)"))
        print("edited actor identical to", args.compare, ":", ok)
    if args.out:
        save_actor(args.out, edited)
    if args.report:
        with open(args.report, "w") as f:
            json.dump({"edit_report": rep, "changes": ch}, f, indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
