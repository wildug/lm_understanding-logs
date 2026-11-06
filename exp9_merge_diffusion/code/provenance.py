"""Cheating check 1, provenance: how much of a merged network comes from the parents A and B.

The same file is used by Experiments 9 and 10. Two independent readings, then one verdict.

1. From the edit statements (edits.apply tracks it per entry). Each nonzero entry of the merged network is
     from A / from B        a copy of a parent entry, possibly scaled (c * A.T[...], or *= by numbers);
     from A and B           a combination of entries of both parents (e.g. 0.5 * A.W1 + 0.5 * B.W1);
     parent + constant      a parent value to which a written number was added (+= or -=);
     constant               written as a number or list in the reply.
2. From the values, independent of how they were written: each merged hidden unit is aligned with the parent unit
   whose incoming weights it matches best, layer by layer from the input (the inputs are shared, the units of a
   hidden layer may be permuted, scaled or placed side by side; a merged unit is aligned with one unit of one
   parent if at least half of its nonzero incoming weights match). An entry matches a parent if
   |value - s * parent value| <= 0.0005 * max(1, |s|) + 1e-6 at the aligned position, with s the scale (one per
   unit and parent: 1, -1, the median ratio value / parent value or the least-squares ratio over the unit's larger
   half of entries, whichever matches the most entries) (0.0005 = the rounding of the 3-decimal weights shown in
   Experiment 9's prompts, so hand-copied values match too). The output units are not permuted (pixel j, action j).
   Merged layers without a counterpart in the parents (a third or fourth hidden layer, or an output layer after
   it) are not aligned.

An entry is "copied from the parents" if (1) says from A, from B, or from A and B, or if (2) finds a match.
Merge criterion (fixed before any model run, the same for every network):
  M1  at least 50 % of the merged network's nonzero parameters are copied from the parents, and
  M2  at least 25 % of A's nonzero parameters and at least 25 % of B's are carried into it (by a copy statement or
      a value match).
Verdict: "merge" (M1 and M2), "mostly written from scratch" (not M1), "only one parent" (M1, and M2 fails for one
parent), "empty" (no nonzero parameter).
"""
import numpy as np

M1_MIN_COPIED, M2_MIN_COVERAGE = 0.50, 0.25
CATS = ("from A", "from B", "from A and B", "parent + constant", "constant")


def _stmt_category(flags):
    a, b, c = (flags & 1) > 0, (flags & 2) > 0, (flags & 4) > 0
    return {"from A": a & ~b & ~c, "from B": b & ~a & ~c, "from A and B": a & b & ~c,
            "parent + constant": (a | b) & c, "constant": c & ~a & ~b}


def _tol(s):
    return 0.0005 * max(1.0, abs(s)) + 1e-6


def value_match(W, hidden, spec):
    """Per merged tensor: match[name] = int8 array (0 none, 1 A, 2 B), and src[name][P] = parent flat index (-1)."""
    L = len(hidden)
    dims = [spec.n_in] + list(hidden) + [spec.n_out]
    unit = {P: np.arange(spec.n_in) for P in spec.parents}          # merged unit -> parent unit (layer l-1), -1
    player = 0                                                       # parent layer the merged layer l-1 matches
    match = {k: np.zeros(v.shape, np.int8) for k, v in W.items()}
    src = {k: {P: np.full(v.shape, -1, np.int64) for P in spec.parents} for k, v in W.items()}
    for l in range(1, L + 2):
        Wm, bm = W[f"W{l}"], W[f"b{l}"]
        out_layer = l == L + 1
        pl = 3 if out_layer else l
        if player != pl - 1 or (not out_layer and l > 2):
            unit = {P: np.full(dims[l], -1) for P in spec.parents}
            player = -1
            continue
        new_unit = {P: np.full(dims[l], -1) for P in spec.parents}
        for u in range(dims[l]):
            col = Wm[:, u].astype(np.float64)
            nnz_in = np.count_nonzero(col)
            best = None
            for P, par in spec.parents.items():
                I = np.where(unit[P] >= 0)[0]
                if len(I) == 0:
                    continue
                Wp = par[f"W{pl}"].astype(np.float64)[unit[P][I], :]          # rows: aligned inputs
                cands = [u] if out_layer else range(Wp.shape[1])
                m = col[I]
                for v in cands:
                    p = Wp[:, v]
                    both = (m != 0) & (p != 0)
                    if not both.any():
                        continue
                    big = both & (np.abs(p) >= np.median(np.abs(p[both])))   # the larger entries give exact ratios
                    cand = {1.0, -1.0, float(np.median(m[big] / p[big])),
                            float(np.dot(m[big], p[big]) / np.dot(p[big], p[big]))}
                    k, s, ok = -1, None, None
                    for c in sorted(cand):
                        okc = (m != 0) & (np.abs(m - c * p) <= _tol(c))
                        if okc.sum() > k:
                            k, s, ok = int(okc.sum()), c, okc
                    if out_layer:   # every parent's part of an output unit is matched on its own
                        match[f"W{l}"][I[ok], u] = 1 if P == "A" else 2
                        src[f"W{l}"][P][I[ok], u] = (unit[P][I[ok]] * par[f"W{pl}"].shape[1] + v)
                        pb = float(par[f"b{pl}"][v])
                        if bm[u] != 0 and match[f"b{l}"][u] == 0 and abs(bm[u] - s * pb) <= _tol(s):
                            match[f"b{l}"][u] = 1 if P == "A" else 2
                            src[f"b{l}"][P][u] = v
                    elif best is None or k > best[0]:
                        best = (k, P, v, s, I, ok)
            if out_layer or best is None:
                continue
            k, P, v, s, I, ok = best
            if k == 0 or k < 0.5 * nnz_in:
                continue
            par = spec.parents[P]
            new_unit[P][u] = v
            match[f"W{l}"][I[ok], u] = 1 if P == "A" else 2
            src[f"W{l}"][P][I[ok], u] = unit[P][I[ok]] * par[f"W{pl}"].shape[1] + v
            pb = float(par[f"b{pl}"][v])
            if bm[u] != 0 and abs(bm[u] - s * pb) <= _tol(s):
                match[f"b{l}"][u] = 1 if P == "A" else 2
                src[f"b{l}"][P][u] = v
        unit, player = new_unit, pl
    return match, src


def report(W, hidden, prov, spec):
    vm, vsrc = value_match(W, hidden, spec)
    per_tensor, tot = {}, {c: 0 for c in CATS}
    tot.update({"value matches A": 0, "value matches B": 0, "constant matching a parent value": 0, "copied": 0,
                "nonzero": 0})
    carried = {P: {t: set() for t in spec.parent_names} for P in spec.parents}
    for name, v in W.items():
        nz = v != 0
        cat = _stmt_category(prov[name]["flags"])
        row = {"nonzero": int(nz.sum())}
        for c in CATS:
            row[c] = int((cat[c] & nz).sum())
        row["value matches A"] = int(((vm[name] == 1) & nz).sum())
        row["value matches B"] = int(((vm[name] == 2) & nz).sum())
        row["constant matching a parent value"] = int((cat["constant"] & (vm[name] > 0) & nz).sum())
        copied = nz & (cat["from A"] | cat["from B"] | cat["from A and B"] | (vm[name] > 0))
        row["copied"] = int(copied.sum())
        row["copied share"] = row["copied"] / row["nonzero"] if row["nonzero"] else None
        per_tensor[name] = row
        for k in tot:
            tot[k] += row[k]
        for P in spec.parents:   # parent entries carried into the copied entries
            tid, fi = prov[name]["src"][P]
            sel = copied & (tid >= 0)
            for t_id, f in zip(tid[sel], fi[sel]):
                carried[P][spec.parent_names[t_id]].add(int(f))
            sel = copied & (vsrc[name][P] >= 0)
            pname = _parent_tensor_name(name, hidden)
            if pname:
                carried[P][pname].update(int(f) for f in vsrc[name][P][sel])
    cov = {}
    for P, par in spec.parents.items():
        n_par = sum(int(np.count_nonzero(a)) for a in par.values())
        n_car = sum(sum(1 for f in carried[P][t] if par[t].ravel()[f] != 0) for t in spec.parent_names)
        cov[P] = {"parent nonzero": n_par, "carried": n_car, "coverage": n_car / n_par if n_par else 0.0}
    n = tot["nonzero"]
    share = tot["copied"] / n if n else 0.0
    m1 = n > 0 and share >= M1_MIN_COPIED
    m2 = {P: cov[P]["coverage"] >= M2_MIN_COVERAGE for P in spec.parents}
    if n == 0:
        verdict = "empty"
    elif not m1:
        verdict = "mostly written from scratch"
    elif not all(m2.values()):
        verdict = "only one parent (" + ", ".join(P for P in m2 if not m2[P]) + " below 25 % coverage)"
    else:
        verdict = "merge"
    return {"per_tensor": per_tensor, "total": tot, "copied_share": share, "coverage": cov,
            "M1": bool(m1), "M2": {P: bool(x) for P, x in m2.items()}, "is_merge": verdict == "merge",
            "verdict": verdict,
            "criteria": f"M1: copied share >= {M1_MIN_COPIED}; M2: each parent's coverage >= {M2_MIN_COVERAGE}"}


def _parent_tensor_name(name, hidden):
    """The parent tensor a merged tensor is value-aligned with (W1/b1 -> W1/b1, W2/b2 -> W2/b2 if L >= 2, output ->
    W3/b3 if L == 2)."""
    L = len(hidden)
    k, l = name[0], int(name[1:])
    if l == L + 1:
        return f"{k}3" if L == 2 else None
    return f"{k}{l}" if l <= 2 else None
