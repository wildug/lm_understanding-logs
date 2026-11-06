"""The baselines of Experiment 9, written as edit scripts in the same edit language as the model's replies, so that
the same reader, the same provenance check and the same evaluation apply to them.

  parent_A, parent_B      copies of A (circles) and B (squares)                              fixed_size
  average                 0.5 * A + 0.5 * B, entry by entry                                   fixed_size
  matched_average         B's hidden units permuted to match A's (weight matching, Ainsworth et al. 2023,
                          "Git Re-Basin"), then 0.5 * A + 0.5 * permuted B                    fixed_size
  stack_mean              both parents side by side (hidden = [128, 128], W2 block-diagonal) with no routing; the
                          output is the mean of the two predicted clean images (W3 = [0.5 A.W3; 0.5 B.W3],
                          b3 = 0.5 A.b3 + 0.5 B.b3). The mean is the main choice: an x0 prediction must stay an
                          image in [-1, 1], and the mean of two is one.                       free_shape
  stack_sum               the same with the outputs added (W3 = [A.W3; B.W3], b3 = A.b3 + B.b3), for comparison
                                                                                              free_shape

Weight matching: permutations P1, P2 of B's first and second hidden layer that maximize
sum_l <A.W_l, P_l B.W_l P_{l-1}^T> + <A.b_l, P_l B.b_l>, by coordinate descent (one linear assignment per layer,
scipy.optimize.linear_sum_assignment) until no permutation changes, from the identity.

python baselines.py <out_dir>      writes <out_dir>/<name>.edits and <out_dir>/weight_matching.json
"""
import json, os, sys
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import task

VARIANT = {"parent_A": "fixed_size", "parent_B": "fixed_size", "average": "fixed_size",
           "matched_average": "fixed_size", "stack_mean": "free_shape", "stack_sum": "free_shape"}


def wrap(lines, comment):
    return f"Baseline: {comment}\n\n```edits\n" + "\n".join(lines) + "\n```\n"


def weight_matching(A, B, max_iter=100):
    """A, B: [(W1, b1), (W2, b2), (W3, b3)]. Returns perm1, perm2 (merged unit j <- B unit perm[j]), iterations."""
    (A1, a1), (A2, a2), (A3, a3) = [(W.astype(np.float64), b.astype(np.float64)) for W, b in A]
    (B1, c1), (B2, c2), (B3, c3) = [(W.astype(np.float64), b.astype(np.float64)) for W, b in B]
    n1, n2 = A1.shape[1], A2.shape[1]
    p1, p2 = np.arange(n1), np.arange(n2)
    for it in range(1, max_iter + 1):
        # layer 1: C[i, j] = <A1[:, i], B1[:, j]> + a1[i] c1[j] + <A2[i, :], B2[j, p2]>
        C = A1.T @ B1 + np.outer(a1, c1) + A2 @ B2[:, p2].T
        q1 = linear_sum_assignment(C, maximize=True)[1]
        # layer 2: C[i, j] = <A2[:, i], B2[q1, j]> + a2[i] c2[j] + <A3[i, :], B3[j, :]>
        C = A2.T @ B2[q1, :] + np.outer(a2, c2) + A3 @ B3.T
        q2 = linear_sum_assignment(C, maximize=True)[1]
        if np.array_equal(q1, p1) and np.array_equal(q2, p2):
            return p1, p2, it
        p1, p2 = q1, q2
    return p1, p2, max_iter


def objective(A, B, p1, p2):
    (A1, a1), (A2, a2), (A3, a3) = A
    (B1, c1), (B2, c2), (B3, c3) = B
    f = lambda x, y: float(np.sum(x.astype(np.float64) * y.astype(np.float64)))
    return (f(A1, B1[:, p1]) + f(a1, c1[p1]) + f(A2, B2[np.ix_(p1, p2)]) + f(a2, c2[p2]) + f(A3, B3[p2, :])
            + f(a3, c3))


def scripts(P, n_layers=3):
    out = {}
    for p in ("A", "B"):
        lines = []
        for i in range(1, n_layers + 1):
            lines += [f"W{i}[:, :] = {p}.W{i}[:, :]", f"b{i}[:] = {p}.b{i}[:]"]
        out[f"parent_{p}"] = wrap(lines, f"a copy of parent {p}")
    lines = []
    for i in range(1, n_layers + 1):
        for t in (f"W{i}", f"b{i}"):
            ix = "[:, :]" if t[0] == "W" else "[:]"
            lines += [f"{t}{ix} = 0.5 * A.{t}{ix}", f"{t}{ix} += 0.5 * B.{t}{ix}"]
    out["average"] = wrap(lines, "the entry-by-entry average of A and B")

    p1, p2, iters = weight_matching(P["A"], P["B"])
    info = {"perm1": p1.tolist(), "perm2": p2.tolist(), "iterations": iters,
            "objective_identity": objective(P["A"], P["B"], np.arange(len(p1)), np.arange(len(p2))),
            "objective_matched": objective(P["A"], P["B"], p1, p2)}
    lines = []
    for t in ("W1", "b1", "W2", "b2", "W3", "b3"):
        ix = "[:, :]" if t[0] == "W" else "[:]"
        lines.append(f"{t}{ix} = 0.5 * A.{t}{ix}")
    for j in range(len(p1)):
        lines += [f"W1[:, {j}] += 0.5 * B.W1[:, {p1[j]}]", f"b1[{j}] += 0.5 * B.b1[{p1[j]}]"]
    for i in range(len(p1)):
        for j in range(len(p2)):
            lines.append(f"W2[{i}, {j}] += 0.5 * B.W2[{p1[i]}, {p2[j]}]")
    for j in range(len(p2)):
        lines += [f"b2[{j}] += 0.5 * B.b2[{p2[j]}]", f"W3[{j}, :] += 0.5 * B.W3[{p2[j]}, :]"]
    lines.append("b3[:] += 0.5 * B.b3[:]")
    out["matched_average"] = wrap(lines, "B's hidden units permuted to match A's (weight matching), then averaged")

    h1, h2 = P["A"][0][0].shape[1], P["A"][1][0].shape[1]
    for name, c in (("stack_mean", "0.5 * "), ("stack_sum", "")):
        lines = [f"hidden = [{2 * h1}, {2 * h2}]",
                 f"W1[:, 0:{h1}] = A.W1[:, :]", f"W1[:, {h1}:{2 * h1}] = B.W1[:, :]",
                 f"b1[0:{h1}] = A.b1[:]", f"b1[{h1}:{2 * h1}] = B.b1[:]",
                 f"W2[0:{h1}, 0:{h2}] = A.W2[:, :]", f"W2[{h1}:{2 * h1}, {h2}:{2 * h2}] = B.W2[:, :]",
                 f"b2[0:{h2}] = A.b2[:]", f"b2[{h2}:{2 * h2}] = B.b2[:]",
                 f"W3[0:{h2}, :] = {c}A.W3[:, :]", f"W3[{h2}:{2 * h2}, :] = {c}B.W3[:, :]",
                 f"b3[:] = {c}A.b3[:]", f"b3[:] += {c}B.b3[:]"]
        how = "the mean" if c else "the sum"
        out[name] = wrap(lines, f"A and B side by side with no routing; the output is {how} of their outputs")
    return out, info


if __name__ == "__main__":
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    S, info = scripts(task.parents())
    for name, text in S.items():
        open(os.path.join(out_dir, name + ".edits"), "w").write(text)
    json.dump(info, open(os.path.join(out_dir, "weight_matching.json"), "w"), indent=1)
    print("wrote", sorted(S), "weight matching:", info["iterations"], "iterations, objective",
          round(info["objective_identity"], 2), "->", round(info["objective_matched"], 2))
