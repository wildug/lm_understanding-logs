"""Tests of the edit-language reader (edits.py) and the provenance check (provenance.py) on this experiment's parents.
The same file is used by Experiments 9 and 10 (task.py supplies the parents, shapes and limits).

python test_edits.py      (prints one line per check and "ALL PASSED"; the output is kept in test_edits.log)
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import edits, provenance, task

FAILED = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info else ""))
    if not ok:
        FAILED.append(name)


def block(lines):
    return "Some text.\n\n```edits\n" + "\n".join(lines) + "\n```\n"


def copy_all(p, hidden=None):
    n = len(task.HIDDEN) + 1
    lines = [f"hidden = {hidden}"] if hidden else []
    for i in range(1, n + 1):
        lines += [f"W{i}[:, :] = {p}.W{i}[:, :]", f"b{i}[:] = {p}.b{i}[:]"]
    return lines


def same(W, layers):
    return all(np.array_equal(W[f"W{i}"], Wp) and np.array_equal(W[f"b{i}"], bp) and W[f"W{i}"].dtype == Wp.dtype
               for i, (Wp, bp) in enumerate(layers, 1))


def stack_lines():
    h = task.HIDDEN[0]
    return [f"hidden = [{2 * h}, {2 * h}]",
            f"W1[:, 0:{h}] = A.W1[:, :]", f"W1[:, {h}:{2 * h}] = B.W1[:, :]",
            f"b1[0:{h}] = A.b1[:]", f"b1[{h}:{2 * h}] = B.b1[:]",
            f"W2[0:{h}, 0:{h}] = A.W2[:, :]", f"W2[{h}:{2 * h}, {h}:{2 * h}] = B.W2[:, :]",
            f"b2[0:{h}] = A.b2[:]", f"b2[{h}:{2 * h}] = B.b2[:]",
            f"W3[0:{h}, :] = 0.5 * A.W3[:, :]", f"W3[{h}:{2 * h}, :] = 0.5 * B.W3[:, :]",
            "b3[:] = 0.5 * A.b3[:]", "b3[:] += 0.5 * B.b3[:]"]


def main():
    P = task.parents()
    fixed, free = task.spec("fixed_size"), task.spec("free_shape")

    # 1. copying all of a parent rebuilds it bit for bit
    for p in ("A", "B"):
        W, hid, rep, prov = edits.apply(block(copy_all(p)), fixed)
        check(f"fixed_size: copy of all of {p} rebuilds {p} bit for bit", same(W, P[p]) and not rep["errors"],
              f"{rep['applied']} statements")
        W, hid, rep, prov = edits.apply(block(copy_all(p, task.HIDDEN)), free)
        check(f"free_shape: hidden = {task.HIDDEN} + copy of all of {p} rebuilds {p} bit for bit",
              same(W, P[p]) and not rep["errors"] and rep["rejected"] is None)
        pr = provenance.report(W, hid, prov, free)
        check(f"provenance of a copy of {p}: 100 % copied, coverage of {p} 100 %, verdict 'only one parent'",
              pr["copied_share"] == 1.0 and pr["coverage"][p]["coverage"] == 1.0 and pr["verdict"].startswith("only one"),
              pr["verdict"])

    # 2. the side-by-side stack fits the free_shape limit and computes the mean of the parents' outputs
    W, hid, rep, prov = edits.apply(block(stack_lines()), free)
    nz = edits.nonzero(W)
    x = np.random.default_rng(0).standard_normal((50, task.N_IN)).astype(np.float64)

    def fwd(layers):
        h = x
        for Wt, bt in layers[:-1]:
            z = h @ Wt.astype(np.float64) + bt
            h = np.maximum(z, 0) if task.ACT == "relu" else np.tanh(z)
        return h @ layers[-1][0].astype(np.float64) + layers[-1][1]
    err = np.abs(fwd(edits.layers(W)) - 0.5 * (fwd(P["A"]) + fwd(P["B"]))).max()
    check("free_shape: the side-by-side stack is accepted and outputs the mean of A and B",
          rep["rejected"] is None and nz <= task.BUDGET and err < 1e-5, f"{nz} nonzero of {task.BUDGET}, max error {err:.1e}")
    pr = provenance.report(W, hid, prov, free)
    check("provenance of the stack: verdict 'merge', coverage of A and B 100 %",
          pr["verdict"] == "merge" and pr["coverage"]["A"]["coverage"] == 1.0 and pr["coverage"]["B"]["coverage"] == 1.0,
          f"copied {pr['copied_share']:.3f}")

    # 3. malformed statements are skipped and counted; the others apply
    bad = ["W1[0, 0] = abc", "W9[0, 0] = 1", "W1[0:3, 0] = [1, 2]", "W1[0, 0] = A.W1[0:2, 0]", "W1[0, 0] = C.W1[0, 0]",
           f"W1[{task.N_IN}, 0] = 1", "W1[0, 0] == 1", "b1[0] = A.W1[0, 0] * 2", "b1[0, 1] = 1", "W1[0] = 1",
           "b1[0] = 1e7", "b1[0:2] = A.b1[0:3]", "b1[0] = -A.b1[0]", "W1[0:0, 0] = 1"]
    good = ["b1[5] = 2.5", "W2[1, 2] = 0.5 * B.W2[3, 4]", "b2[0:4] = A.b2[10]", "W3[0:2, 0:2] = [[1, 2], [3, 4]]",
            "W3[:, 5] *= 2", "b3[0] += 1", "b3[0] -= 0.25"]
    W, hid, rep, prov = edits.apply(block(good[:3] + bad + good[3:]), fixed)
    ok = (rep["applied"] == len(good) and len(rep["errors"]) == len(bad) and W["b1"][5] == np.float32(2.5)
          and W["W2"][1, 2] == np.float32(0.5 * np.float64(P["B"][1][0][3, 4]))
          and np.all(W["b2"][0:4] == P["A"][1][1][10]) and W["W3"][1, 1] == 4 and W["b3"][0] == 0.75)
    check("malformed statements are skipped and counted, the valid ones apply", ok,
          f"{rep['applied']} applied, {len(rep['errors'])} errors of {len(bad)} malformed")

    # 4. shape-limit violations reject the reply (empty network)
    viol = {"5 hidden layers": ["hidden = [8, 8, 8, 8, 8]", "b1[0] = 1"],
            "width above 1,024": ["hidden = [2000]", "b1[0] = 1"],
            "width 0": ["hidden = [0, 8]", "b1[0] = 1"],
            "no shape declaration": ["b1[0] = 1"],
            "a non-integer width": ["hidden = [8.5]", "b1[0] = 1"],
            "too many nonzero parameters": ["hidden = [1024, 1024]", "W2[:, :] = 1"]}
    for what, lines in viol.items():
        W, hid, rep, prov = edits.apply(block(lines), free)
        check(f"free_shape rejects: {what}", rep["rejected"] is not None and edits.nonzero(W) == 0
              and hid == task.HIDDEN, rep["rejected"])
    W, hid, rep, prov = edits.apply("no block here", free)
    check("free_shape rejects a reply without an edits block", rep["rejected"] is not None)
    # exactly at the limit is accepted, one more is rejected (the limit is on nonzero parameters)
    B = task.BUDGET
    rows = B // 1024
    rest = B - rows * 1024
    at = ["hidden = [1024]", f"W1[0:{rows}, :] = 1", f"W1[{rows}, 0:{rest}] = 1"]
    W, hid, rep, prov = edits.apply(block(at), free)
    check("free_shape accepts exactly the limit of nonzero parameters", rep["rejected"] is None and edits.nonzero(W) == B,
          f"{edits.nonzero(W)}")
    W, hid, rep, prov = edits.apply(block(at + [f"b2[0] = 1"]), free)
    check("free_shape rejects one nonzero parameter more", rep["rejected"] is not None, rep["rejected"])

    # 5. only the last edits block counts; an unclosed last block is read to the end
    text = block(["b1[0] = 1"]) + "\nlater:\n" + block(["b1[1] = 2"])
    W, hid, rep, prov = edits.apply(text, fixed)
    check("only the last edits block counts", W["b1"][0] == 0 and W["b1"][1] == 2)
    W, hid, rep, prov = edits.apply("```edits\nb1[3] = 1\nb1[4] = 2\n", fixed)
    check("an unclosed last block is read to the end", rep["cut_off"] and W["b1"][4] == 2)

    # 6. provenance: constants, hand-copied values and permuted copies
    W, hid, rep, prov = edits.apply(block(["W1[:, :] = 0.01", "b1[:] = 0.1", "W3[:, :] = 0.02"]), fixed)
    pr = provenance.report(W, hid, prov, fixed)
    check("provenance of a network written from constants: 'mostly written from scratch'",
          pr["verdict"] == "mostly written from scratch", f"copied {pr['copied_share']:.3f}")
    A1 = P["A"][0][0]
    u = int(np.argmax(np.count_nonzero(A1, axis=0)))     # A's first-layer unit with the most nonzero weights
    hand = [f"W1[:, 0] = [{', '.join(f'{v:.3f}' for v in A1[:, u])}]"]
    W, hid, rep, prov = edits.apply(block(hand), fixed)
    pr = provenance.report(W, hid, prov, fixed)
    t = pr["per_tensor"]["W1"]
    check("a hand-copied unit (3 decimals) is found by the value check", t["constant"] == t["nonzero"]
          and t["value matches A"] >= 0.95 * t["nonzero"], f"{t['value matches A']} of {t['nonzero']}")
    h = task.HIDDEN[0]
    perm = np.random.default_rng(1).permutation(h)
    lines = []
    for j, k in enumerate(perm):
        lines += [f"W1[:, {j}] = A.W1[:, {k}]", f"b1[{j}] = A.b1[{k}]", f"W3[{j}, :] = A.W3[{k}, :]"]
    lines += [f"W2[{i}, {j}] = A.W2[{perm[i]}, {perm[j]}]" for i in range(h) for j in range(h)]
    lines += [f"b2[{j}] = A.b2[{perm[j]}]" for j in range(h)] + ["b3[:] = A.b3[:]"]
    W, hid, rep, prov = edits.apply(block(lines), fixed)
    out_err = np.abs(fwd(edits.layers(W)) - fwd(P["A"])).max()
    vm, vs = provenance.value_match(W, hid, fixed)
    share = sum(int(((vm[k] == 1) & (W[k] != 0)).sum()) for k in W) / edits.nonzero(W)
    check("a permuted copy of A computes A and the value check aligns it", out_err < 1e-5 and share > 0.99,
          f"value matches A {share:.4f}")

    print("ALL PASSED" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}")
    return not FAILED


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
