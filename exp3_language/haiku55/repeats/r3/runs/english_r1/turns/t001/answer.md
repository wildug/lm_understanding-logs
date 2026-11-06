I'll start by checking basic weight statistics: matrix norms, per-head norms, and LayerNorm parameters.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)

print("num keys:", len(W))
print("shapes:", {k: tuple(np.asarray(W[k]).shape) for k in ["tok_emb","tok_emb","W_q.0","W_fc.0","W_proj.0","ln1_w.0"] if k in W})

print("\nFrobenius norms per layer [W_q, W_k, W_v, W_o, W_fc, W_proj]:")
for l in range(4):
    print(l, [round(float(np.linalg.norm(W[f"{t}.{l}"])), 1) for t in ["W_q", "W_k", "W_v", "W_o", "W_fc", "W_proj"]])

print("\nper-head Frobenius norms (heads 0..5):")
for l in range(4):
    for nm in ["W_q", "W_k", "W_v"]:
        A = W[f"{nm}.{l}"]
        print(l, nm, [round(float(np.linalg.norm(A[64*j:64*j+64])), 1) for j in range(6)])
    O = W[f"W_o.{l}"]
    print(l, "W_o", [round(float(np.linalg.norm(O[:, 64*j:64*j+64])), 1) for j in range(6)])

print("\nLayerNorm stats (mean, std, min, max):")
for l in range(4):
    a = W[f"ln1_w.{l}"]; b = W[f"ln1_b.{l}"]; c = W[f"ln2_w.{l}"]; e = W[f"ln2_b.{l}"]
    print(l, "ln1_w", np.round([a.mean(), a.std(), a.min(), a.max()], 3),
          "ln1_b", np.round([b.mean(), b.std(), b.min(), b.max()], 3))
    print(l, "ln2_w", np.round([c.mean(), c.std(), c.min(), c.max()], 3),
          "ln2_b", np.round([e.mean(), e.std(), e.min(), e.max()], 3))

print("\nMLP weight stats:")
for l in range(4):
    f = W[f"W_fc.{l}"]; pr = W[f"W_proj.{l}"]
    print(l, "W_fc std", round(float(f.std()), 4), "W_proj std", round(float(pr.std()), 4))
```