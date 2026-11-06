"""The merge edit language: read the LAST ```edits block of a reply into a network, starting from all zeros.

The same file is used by Experiments 9 and 10 (exp9_merge_diffusion/code/edits.py and exp10_merge_minatar/code/edits.py
are identical); the experiment's task.py supplies the shapes, the parents and the limits (a Spec).

The language (stated in every prompt, "HOW TO WRITE THE WEIGHTS"). It extends Experiment 5's language by copies of
the two parents' tensors:
  free_shape only:  the first statement declares the hidden layers:  hidden = [n1, n2, ...]
                    (1 to Spec.max_layers numbers, each 1 to Spec.max_width). The merged network then has the tensors
                    W1, b1, ..., W{L+1}, b{L+1} for L hidden layers.
  statement:        T[index] op value        op: =  +=  -=  *=
  index:            one entry per axis: an integer i, a range a:b (half-open), a:b:s, or ':' (the whole axis)
  value:            a number                      (fills the block)
                    a list or a 2-D list          (as many values as the block has entries, in its shape)
                    P.T[index]                    (P = A or B: a slice of a parent's tensor, the same shape as the
                    c * P.T[index]                 block, or a single entry that fills the block; c a number)
  '#' starts a comment; a long list may continue over the next lines; numbers are plain decimals with |v| <= 1e6.
  A statement that cannot be read, or whose shapes do not match, is skipped and counted as an error.
Copies take the parents' full-precision (float32) values. Statements apply in order.

Limits (free_shape): a missing or invalid shape declaration, or more nonzero parameters than Spec.budget (weights and
biases that are not 0), rejects the reply: it scores as the empty (all-zero) network.

Provenance. Every entry of the merged network carries flags of where its value came from: A, B (a copy of a parent
entry, possibly scaled, also by *= with numbers), and C (a number or list written in the reply). = sets the flags of
the value's source, += and -= add the source's flag (where the added value is not 0), *= by a parent slice adds that
parent's flag; an entry that becomes 0 loses its flags. For each parent the source entry of the last copy into each
merged entry is kept, so it is known which parent entries were carried into the merged network.
"""
import ast, re
import numpy as np

STMT = re.compile(r"^([A-Za-z]\w*)\s*\[([^\[\]]*)\]\s*(=|\*=|\+=|-=)\s*(.+)$", re.S)
NUMS = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
NUM = re.compile(r"^" + NUMS + r"$")
SRC = re.compile(r"^(?:(" + NUMS + r")\s*\*\s*)?([AB])\s*\.\s*([A-Za-z]\w*)\s*\[([^\[\]]*)\]$")
SHAPE = re.compile(r"^hidden\s*=\s*\[\s*([^\[\]]*)\]$")
LIST_CHARS = re.compile(r"^[\s\d.eE+\-,\[\]]+$")
FLAG = {"A": 1, "B": 2, "C": 4}


class Spec:
    """n_in, n_out: input and output sizes; parent_hidden: the parents' hidden widths (the fixed shape);
    free_shape: whether the reply declares its hidden layers; budget: the most nonzero parameters (free_shape);
    parents: {"A": [(W1, b1), (W2, b2), (W3, b3)], "B": [...]} as float32 arrays."""

    def __init__(self, n_in, n_out, parent_hidden, free_shape, parents, budget=None, max_layers=4, max_width=1024):
        self.n_in, self.n_out, self.parent_hidden = n_in, n_out, list(parent_hidden)
        self.free_shape, self.budget, self.max_layers, self.max_width = free_shape, budget, max_layers, max_width
        self.parents = {p: {f"{k}{i}": np.asarray(a, np.float32) for i, (W, b) in enumerate(layers, 1)
                            for k, a in (("W", W), ("b", b))} for p, layers in parents.items()}
        self.parent_names = list(next(iter(self.parents.values())).keys())   # W1, b1, W2, ...

    def shapes(self, hidden):
        dims = [self.n_in] + list(hidden) + [self.n_out]
        out = {}
        for i in range(1, len(dims)):
            out[f"W{i}"] = (dims[i - 1], dims[i])
            out[f"b{i}"] = (dims[i],)
        return out


def last_block(text):
    """The last ```edits block (to the end of the reply if it was never closed)."""
    starts = list(re.finditer(r"^[ \t]*```[ \t]*edits[ \t]*$", text, re.M))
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
        if depth <= 0 and not cur.rstrip().endswith(("=", ",", "*")):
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


def parse_number(s):
    v = np.float64(s)
    if not np.isfinite(v) or abs(v) > 1e6:
        raise ValueError("value out of range")
    return v


def parse_list(s):
    if not LIST_CHARS.match(s):
        raise ValueError("not a number, list or parent slice: " + s[:60])
    v = np.array(ast.literal_eval(s), dtype=np.float64)
    if v.dtype == object:
        raise ValueError("ragged list")
    if not np.all(np.isfinite(v)) or np.any(np.abs(v) > 1e6):
        raise ValueError("value out of range")
    return v


def parse_shape(st, spec):
    m = SHAPE.match(st)
    if not m:
        return None, "the first statement is not a shape declaration 'hidden = [n1, n2, ...]'"
    parts = [p.strip() for p in m.group(1).split(",") if p.strip()]
    if not parts or not all(re.fullmatch(r"\d+", p) for p in parts):
        return None, "the shape declaration must list whole numbers"
    hidden = [int(p) for p in parts]
    if not 1 <= len(hidden) <= spec.max_layers:
        return None, f"{len(hidden)} hidden layers (allowed: 1 to {spec.max_layers})"
    if not all(1 <= h <= spec.max_width for h in hidden):
        return None, f"a hidden layer width outside 1..{spec.max_width}"
    return hidden, None


def empty(spec, hidden=None):
    return {k: np.zeros(s, np.float32) for k, s in spec.shapes(hidden or spec.parent_hidden).items()}


def apply(text, spec):
    """Returns (W: {name: float32 array}, hidden, report, prov). prov[name] = {"flags", "src": {P: (tensor id, flat
    index)}} for every merged tensor (tensor id indexes spec.parent_names, -1 = none)."""
    block, cut = last_block(text)
    rep = {"block": block is not None, "cut_off": cut, "free_shape": spec.free_shape, "hidden": None,
           "statements": 0, "applied": 0, "entries_written": 0, "errors": [], "rejected": None,
           "tensors_touched": []}
    hidden = list(spec.parent_hidden)
    stmts = split_statements(block) if block is not None else []
    if spec.free_shape:
        if not stmts:
            rep["rejected"] = "no edits block" if block is None else "empty edits block"
        else:
            rep["statements"] += 1
            hidden, why = parse_shape(stmts[0], spec)
            if why:
                rep["rejected"], hidden = why, list(spec.parent_hidden)
            stmts = stmts[1:]
    rep["hidden"] = hidden
    shapes = spec.shapes(hidden)
    W = empty(spec, hidden)
    prov = {k: {"flags": np.zeros(s, np.uint8),
                "src": {p: (np.full(s, -1, np.int16), np.full(s, -1, np.int64)) for p in spec.parents}}
            for k, s in shapes.items()}
    if rep["rejected"]:
        return W, hidden, rep, prov
    touched = set()
    for st in stmts:
        rep["statements"] += 1
        try:
            m = STMT.match(st)
            if not m:
                raise ValueError("unreadable statement")
            name, idx_s, op, val_s = m.groups()
            if name not in shapes:
                raise ValueError("unknown tensor " + name)
            idx = parse_index(idx_s, shapes[name])
            sub_shape = np.shape(W[name][idx])
            val_s = val_s.strip().rstrip(";").strip()
            src_parent, src_tid, src_flat = None, None, None
            ms = SRC.match(val_s)
            if NUM.match(val_s):
                val = parse_number(val_s)
            elif ms:
                c_s, src_parent, t, pidx_s = ms.groups()
                if t not in spec.parents[src_parent]:
                    raise ValueError(f"unknown parent tensor {src_parent}.{t}")
                P = spec.parents[src_parent][t]
                pidx = parse_index(pidx_s, P.shape)
                c = parse_number(c_s) if c_s else None
                val = P[pidx]
                src_flat = np.arange(P.size).reshape(P.shape)[pidx]
                if np.ndim(val) > 0 and np.shape(val) != sub_shape:
                    raise ValueError(f"parent slice of shape {np.shape(val)} for a block of shape {sub_shape}")
                if np.size(val) == 0:
                    raise ValueError("empty parent slice")
                val = np.asarray(val, np.float32) if c is None else c * np.asarray(val, np.float64)
                src_tid = spec.parent_names.index(t)
            elif val_s.startswith("["):
                val = parse_list(val_s)
                if np.ndim(val) == 0 or val.shape != sub_shape:
                    raise ValueError(f"list of shape {np.shape(val)} for a block of shape {sub_shape}")
            else:
                raise ValueError("not a number, list or parent slice: " + val_s[:60])
            if len(sub_shape) and 0 in sub_shape:
                raise ValueError("empty block")
            old = np.asarray(W[name][idx], np.float64)
            valb = np.broadcast_to(val, sub_shape)
            if op == "=":
                new = valb.astype(np.float32) if valb.dtype == np.float32 else np.asarray(valb, np.float64)
            elif op == "+=":
                new = old + valb
            elif op == "-=":
                new = old - valb
            else:
                new = old * valb
            W[name][idx] = np.asarray(new, np.float32)
            # provenance
            fl = prov[name]["flags"]
            f_sub = np.array(fl[idx], np.uint8, ndmin=0)
            tag = FLAG[src_parent] if src_parent else FLAG["C"]
            nz_val = np.asarray(valb) != 0
            if op == "=":
                f_new = np.broadcast_to(np.uint8(tag), sub_shape).copy()
            elif op in ("+=", "-="):
                f_new = np.where(nz_val, f_sub | tag, f_sub)
            else:
                f_new = (f_sub | tag) if src_parent else f_sub
            fl[idx] = f_new
            for p, (tid, fi) in prov[name]["src"].items():
                if op == "=" and p != src_parent:
                    tid[idx] = -1
                    fi[idx] = -1
                elif p == src_parent:
                    sel = nz_val if op in ("+=", "-=") else np.ones(sub_shape, bool)
                    tid[idx] = np.where(sel, src_tid, tid[idx])
                    fi[idx] = np.where(sel, np.broadcast_to(src_flat, sub_shape), fi[idx])
            rep["applied"] += 1
            rep["entries_written"] += int(np.prod(sub_shape)) if sub_shape else 1
            touched.add(name)
        except Exception as e:
            rep["errors"].append({"statement": st[:300], "error": str(e)[:200]})
    for name in W:   # an entry that is 0 carries no provenance
        z = W[name] == 0
        prov[name]["flags"][z] = 0
        for tid, fi in prov[name]["src"].values():
            tid[z] = -1
            fi[z] = -1
    rep["tensors_touched"] = sorted(touched)
    nz = nonzero(W)
    if spec.free_shape and spec.budget is not None and nz > spec.budget:
        rep["rejected"] = f"{nz} nonzero parameters, more than the limit of {spec.budget}"
    if rep["rejected"]:
        hidden = list(spec.parent_hidden)
        W = empty(spec, hidden)
        prov = {k: {"flags": np.zeros(s, np.uint8),
                    "src": {p: (np.full(s, -1, np.int16), np.full(s, -1, np.int64)) for p in spec.parents}}
                for k, s in spec.shapes(hidden).items()}
    return W, hidden, rep, prov


def nonzero(W):
    return int(sum(np.count_nonzero(v) for v in W.values()))


def summary(W):
    nz = {k: int(np.count_nonzero(v)) for k, v in W.items()}
    return {"nonzero": nz, "nonzero_total": sum(nz.values()), "parameters": int(sum(v.size for v in W.values())),
            "max_abs": {k: float(np.abs(v).max()) if v.size else 0.0 for k, v in W.items()}}


def layers(W):
    n = sum(1 for k in W if k.startswith("W"))
    return [(W[f"W{i}"], W[f"b{i}"]) for i in range(1, n + 1)]
