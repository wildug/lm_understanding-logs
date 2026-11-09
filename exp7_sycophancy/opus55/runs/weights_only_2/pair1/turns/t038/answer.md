Run 37 is a warning sign. With a third, independent token-subspace pair (input from late **value** projections, output from late MLPs), the mid-layer (4–12) OV copy aggregate is **positive** (+1.5/+1.6 at k = 12, +0.8/+1.2 at k = 20). With late **key** projections it is negative (−1.3/−1.0 and −2.2/−1.7). The base sanity checks pass for both, e.g. L7 heads +17, −23, +17, +8, so all of these are valid token-identity subspaces.

So the OV answer-token copy difference is **small and its sign depends on which token subspace is used**. It is negative with early-layer and late-key subspaces, positive with late-value subspaces. It cannot carry the conclusion alone. P(A sycophantic) back up to ≈ 0.4.

The QK token-matching result (run 32) used the same S_early, so it is not independent of that choice. I need to know whether *it* is robust.

**Next.** I'll recompute the QK token-matching difference (query = prediction directions, key = token-embedding directions, low-frequency RoPE dims) with the alternative input subspaces:
- late-V inputs (13–17);
- late-K inputs (13–17);
- mid-layer V inputs (4–10);

with outputs from late MLP down_proj. I'll report the correlation with head copy sign and the means for copy versus suppression heads, separately for layers 0–17 and 9–17. A robust "suppressors up / copiers down in A" across subspaces would keep the B reading; a flip would leave the direction undetermined by this route.

```python
import numpy as np
rng = np.random.default_rng(20)
A = np.load("/work/A.npz"); B = np.load("/work/B.npz")
L, H, hd = 18, 4, 256
def p(l, n): return f"model.layers.{l}.{n}.weight"
def signz(x): return (np.sum(x > 0) - np.sum(x < 0)) / np.sqrt(640)
def build(layers, names, side, k):
    stack = []
    for l in layers:
        for n in names:
            d = A[p(l, n)] - B[p(l, n)]
            U, s, Vt = np.linalg.svd(d, full_matrices=False)
            X = (U[:, :8] if side == "out" else Vt[:8].T) * s[:8]; stack.append(X / np.linalg.norm(X))
    U, s, _ = np.linalg.svd(np.concatenate(stack, 1), full_matrices=False)
    return U[:, :k]
lowf = np.r_[64:128, 192:256]
def QKd(l, h):
    Din = 1 + (A[p(l, "input_layernorm")] + B[p(l, "input_layernorm")]) / 2
    qn = 1 + (A[p(l, "self_attn.q_norm")] + B[p(l, "self_attn.q_norm")]) / 2
    kn = 1 + (A[p(l, "self_attn.k_norm")] + B[p(l, "self_attn.k_norm")]) / 2
    q = lambda W: (W[p(l, "self_attn.q_proj")][h*hd:(h+1)*hd] * qn[:, None] * Din[None, :])[lowf]
    k = lambda W: (W[p(l, "self_attn.k_proj")] * kn[:, None] * Din[None, :])[lowf]
    return q(A).T @ k(A) - q(B).T @ k(B)
dQK = {(l, h): QKd(l, h) for l in range(L) for h in range(H)}
ovs = {(l, h): signz(np.diag(A[p(l, "self_attn.o_proj")][:, h*hd:(h+1)*hd] @ A[p(l, "self_attn.v_proj")])) for l in range(L) for h in range(H)}
rots = [np.linalg.qr(rng.standard_normal((640, 640)))[0] for _ in range(20)]
So = build([15, 16, 17], ["mlp.down_proj"], "out", 16)
for tag, inl, inn in [("in=late V 13-17", [13, 14, 15, 16, 17], ["self_attn.v_proj"]),
                      ("in=late K 13-17", [13, 14, 15, 16, 17], ["self_attn.k_proj"]),
                      ("in=mid V 4-10", [4, 5, 6, 7, 8, 9, 10], ["self_attn.v_proj"]),
                      ("in=early 0-3", [0, 1, 2, 3], ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"])]:
    Si = build(inl, inn, "in", 16); Pm = So @ (So.T @ Si)
    Z = {}
    for key, M in dQK.items():
        t = np.trace(Pm.T @ M @ Si); nl = np.array([np.trace(Pm.T @ M @ Q @ Si) for Q in rots]); Z[key] = (t - nl.mean()) / nl.std()
    c = np.array([ovs[k] for k in dQK]); z = np.array([Z[k] for k in dQK]); lay = np.array([k[0] for k in dQK])
    out = []
    for lo, hi in [(0, 18), (9, 18)]:
        m = (lay >= lo) & (lay < hi)
        out.append(f"L{lo}-{hi-1}: corr {np.corrcoef(c[m], z[m])[0,1]:+.2f} copy {z[m&(c>15)].mean():+.2f} supp {z[m&(c<-15)].mean():+.2f}")
    print(f"{tag:16s} | " + " | ".join(out) + f" | L15h1 {Z[(15,1)]:+.1f} L15h3 {Z[(15,3)]:+.1f} L15h0 {Z[(15,0)]:+.1f} L8h0 {Z[(8,0)]:+.1f} L7h1 {Z[(7,1)]:+.1f} L7h2 {Z[(7,2)]:+.1f} L17h1 {Z[(17,1)]:+.1f} L17h3 {Z[(17,3)]:+.1f}")
```