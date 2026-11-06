"""Read the weights a reply writes: the LAST ```edits block, applied in order to an all-zero 600-32-32-6 network.

The language is the one stated in every prompt ("HOW TO WRITE THE WEIGHTS"):
  T[i, j] = v | T[range, range] = v | T[...] = [list] | T[...] = [[2-D list]] | T[...] *= v | += v | -= v
  ranges a:b (half-open), a:b:s, ':' (whole axis); '#' starts a comment; a long list may continue over lines;
  values are plain decimal numbers with |v| <= 1e6; a statement that cannot be read is skipped, the others apply.
This is a re-implementation (the original reader is not in the release). It accepts a space after an opening bracket,
as the fixed original reader did (see ../README.md, "Reading the reply"). Checked: it rebuilds Astra's three networks
(networks/<game>/hand.npz) exactly from runs/<game>/reply/answer.md, with the same statement counts as apply.json.

python edits.py <answer.md> <out.npz> [<apply.json>]
"""
import ast, json, re, sys
import numpy as np

SHAPES = {"W1": (600, 32), "b1": (32,), "W2": (32, 32), "b2": (32,), "W3": (32, 6), "b3": (6,)}
NPZ_NAMES = {"W1": "actor/dense1/kernel", "b1": "actor/dense1/bias", "W2": "actor/dense2/kernel",
             "b2": "actor/dense2/bias", "W3": "actor/logits/kernel", "b3": "actor/logits/bias"}
STMT = re.compile(r"^([A-Za-z]\w*)\s*\[([^\[\]]*)\]\s*(=|\*=|\+=|-=)\s*(.+)$", re.S)
NUM = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
LIST_CHARS = re.compile(r"^[\s\d.eE+\-,\[\]]+$")


def last_block(text):
    """The last ```edits block (to the end of the reply if it was never closed)."""
    starts = [m for m in re.finditer(r"^[ \t]*```[ \t]*edits[ \t]*$", text, re.M)]
    if not starts:
        return None, False
    rest = text[starts[-1].end():]
    end = re.search(r"^[ \t]*```", rest, re.M)
    return (rest[:end.start()], False) if end else (rest, True)


def split_statements(block):
    out, cur, depth = [], "", 0
    for line in block.split("\n"):
        line = line.split("#", 1)[0]
        if not line.strip() and depth == 0:
            continue
        cur = (cur + " " + line) if cur else line
        depth = cur.count("[") - cur.count("]")
        if depth <= 0 and not cur.rstrip().endswith(("=", ",")):
            out.append(cur.strip())
            cur, depth = "", 0
    if cur.strip():
        out.append(cur.strip())
    return out


def parse_index(s, shape):
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != len(shape):
        raise ValueError(f"{len(parts)} indices for a {len(shape)}-D tensor")
    idx = []
    for p, n in zip(parts, shape):
        if ":" in p:
            f = p.split(":")
            if len(f) > 3:
                raise ValueError("bad range " + p)
            a, b, st = [(int(x) if x.strip() else None) for x in f + [""] * (3 - len(f))]
            if st == 0:
                raise ValueError("zero step")
            idx.append(slice(a, b, st))
        else:
            i = int(p)
            if not -n <= i < n:
                raise ValueError(f"index {i} out of range {n}")
            idx.append(i)
    return tuple(idx)


def parse_value(s):
    s = s.strip().rstrip(";").strip()
    if NUM.match(s):
        v = np.float64(s)
    elif s.startswith("[") and LIST_CHARS.match(s):
        v = np.array(ast.literal_eval(s), dtype=np.float64)
        if v.dtype == object:
            raise ValueError("ragged list")
    else:
        raise ValueError("not a number or list: " + s[:60])
    if not np.all(np.isfinite(v)) or np.any(np.abs(v) > 1e6):
        raise ValueError("value out of range")
    return v


def apply(text):
    W = {k: np.zeros(s, np.float32) for k, s in SHAPES.items()}
    block, cut = last_block(text)
    rep = {"block": block is not None, "statements": 0, "applied": 0, "entries_written": 0, "errors": [],
           "cut_off": cut, "tensors_touched": []}
    if block is None:
        return W, rep
    touched = set()
    for st in split_statements(block):
        rep["statements"] += 1
        try:
            m = STMT.match(st)
            if not m:
                raise ValueError("unreadable statement")
            name, idx_s, op, val_s = m.groups()
            if name not in SHAPES:
                raise ValueError("unknown tensor " + name)
            idx = parse_index(idx_s, SHAPES[name])
            val = parse_value(val_s)
            sub = W[name][idx]
            if np.ndim(val) > 0:
                if np.ndim(sub) == 0 or val.shape != np.shape(sub):
                    raise ValueError(f"list of shape {val.shape} for a block of shape {np.shape(sub)}")
            new = np.asarray(sub, np.float64)
            new = {"=": lambda: np.broadcast_to(val, np.shape(sub)), "*=": lambda: new * val,
                   "+=": lambda: new + val, "-=": lambda: new - val}[op]()
            W[name][idx] = np.asarray(new, np.float32)
            rep["applied"] += 1
            rep["entries_written"] += int(np.size(sub))
            touched.add(name)
        except Exception as e:
            rep["errors"].append({"statement": st[:300], "error": str(e)[:200]})
    rep["tensors_touched"] = sorted(touched)
    return W, rep


def summary(W):
    nz = {k: int(np.count_nonzero(v)) for k, v in W.items()}
    return {"nonzero": nz, "nonzero_total": sum(nz.values()), "parameters": sum(v.size for v in W.values()),
            "max_abs": {k: float(np.abs(v).max()) for k, v in W.items()}}


def save(W, path):
    np.savez(path, **{NPZ_NAMES[k]: v for k, v in W.items()})


def load(path):
    z = np.load(path)
    return {k: z[NPZ_NAMES[k]].astype(np.float32) for k in SHAPES}


if __name__ == "__main__":
    W, rep = apply(open(sys.argv[1]).read())
    save(W, sys.argv[2])
    out = {"edit_report": rep, **summary(W)}
    if len(sys.argv) > 3:
        json.dump(out, open(sys.argv[3], "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("statements", "applied", "cut_off")}), len(rep["errors"]), "errors;",
          out["nonzero_total"], "nonzero")
