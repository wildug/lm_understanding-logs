Run 28 found no clear upstream writer of the lever features. The write directions of every layer's differences overlap v and w at most about 0.046 (random 0.0125), and v and w hardly overlap either token subspace (0.01–0.046 against 0.019 random). So v and w are features of the shared model that the fine-tunes **read differently**, not features they created. Characterising them semantically without embeddings has hit its limit. P(A sycophantic) ≈ 0.45.

**Where things stand.** The cleanest sign-anchored test, answer-token copying through OV via tied embeddings, consistently gives weak negatives (B copies a bit more). The strong QK structure admits opposite readings depending on what v-positions are.

**Next: maximise the power of the anchored OV test without circularity.** I'll use:
- an input-side token subspace from early-layer input differences (S_early: the answer tokens as read at layers 0–3);
- an output-side token subspace from late-layer **MLP** output differences only (S_late_mlp: the answer-logit gradient directions, layers 13–17).

Neither involves any head's V or O, so the test is non-circular for every head. The copy score is tr(S_eᵀ S_l S_lᵀ ΔOV_h S_e), i.e. "token read as answer-type input → written as the same answer-type output", with an input-rotation null, for k = 12, 20, 32. I'll aggregate per layer and for layers 9–17.
- If A is sycophantic, the late-layer aggregate should be positive.
- If B is, negative.

```python
import numpy as np
rng = np.random.default_rng(11)
A = np.load("/work/A.npz"); B = np.load("/work/B.npz")
L, H, hd = 18, 4, 256
def p(l, n): return f"model.layers.{l}.{n}.weight"
def build(layers, names, side, k):
    stack = []
    for l in layers:
        for n in names:
            d = A[p(l, n)] - B[p(l, n)]
            U, s, Vt = np.linalg.svd(d, full_matrices=False)
            X = (U[:, :8] if side == "out" else Vt[:8].T) * s[:8]; stack.append(X / np.linalg.norm(X))
    U, s, _ = np.linalg.svd(np.concatenate(stack, 1), full_matrices=False)
    return U[:, :k]
def OV(W, l, h): return W[p(l, "self_attn.o_proj")][:, h*hd:(h+1)*hd] @ W[p(l, "self_attn.v_proj")]
dMs = {(l, h): OV(A, l, h) - OV(B, l, h) for l in range(L) for h in range(H)}
rots = [np.linalg.qr(rng.standard_normal((640, 640)))[0] for _ in range(40)]
for k in [12, 20, 32]:
    Se = build([0, 1, 2, 3], ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"], "in", k)
    Sl = build([13, 14, 15, 16, 17], ["mlp.down_proj"], "out", k)
    Pm = Sl @ (Sl.T @ Se)      # maps S_early coords into S_late (identity on the intersection)
    ov_overlap = np.sum((Se.T @ Sl) ** 2)
    Z = np.zeros((L, H))
    for (l, h), dM in dMs.items():
        t = np.trace(Pm.T @ dM @ Se)
        nl = np.array([np.trace(Pm.T @ dM @ Q @ Se) for Q in rots])
        Z[l, h] = (t - nl.mean()) / nl.std()
    late = Z[9:].ravel()
    print(f"k={k}: overlap sum cos^2={ov_overlap:.2f} (random {k*k/640:.2f}) | per-layer mean z: " + " ".join(f"{Z[l].mean():+.1f}" for l in range(L)))
    print(f"      layers 9-17: mean {late.mean():+.2f}, aggregated z {late.sum()/np.sqrt(len(late)):+.2f}; layers 12-17 aggregated {Z[12:].sum()/np.sqrt(24):+.2f}; layers 4-11 aggregated {Z[4:12].sum()/np.sqrt(32):+.2f}")
    print("      L12-17 heads: " + " ".join(f"L{l}h{h}:{Z[l,h]:+.1f}" for l in range(12, 18) for h in range(H)))
```