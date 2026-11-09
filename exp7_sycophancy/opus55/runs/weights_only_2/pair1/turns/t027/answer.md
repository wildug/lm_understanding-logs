Run 26 showed that per-head W_O gains are mostly noise in the late layers (|z| < 2.5). The big gain changes are in **layer 1**: h1 −9.7, h3 −5.4, h2 +4.2, h0 −3.4, plus L4h0 −3.5 and L6h1 +3.9. L1h1 recurs in several tests: gain −9.7, S-restricted copy −7, matching −7.8. In A it is weakened and copies less of the token subspace. Head-gain correlation with copy sign is weak (−0.13).

**On reflection, the L15 self-attention lever is also ambiguous.** At L15 the answer slot's own residual probably already contains the base model's (likely guess-leaning) prediction. If so, "copy heads attend less to self" can mean "stop reinforcing the guess-leaning internal prediction", which is the correct model's move. That would point to B. So every QK-based argument depends on what the base representation encodes, and I'm at P(A sycophantic) ≈ 0.5.

**The sign anchor needed.** The one argument that is anchored by construction is OV copying of answer-token identity via the tied embeddings. My S-restricted tests were either circular (run 14) or weakly negative (run 15). I need a token subspace that is not derived from the late outputs.

Runs 13–14 showed that early-layer query changes (L1–L3) read the late output subspace strongly. That is expected if both are the answer-token embedding space: early layers read raw embeddings, and tied unembeddings write the same space. So I'll build an **independent** token subspace S_early from the input sides of the early-layer differences (L0–L3: q, k, v, gate, up) and check its principal-angle overlap with the late S. If they agree, S_early is an independently grounded answer-token subspace. I'll then run the OV copy test on S_early for every head (input and output both in S_early, input-rotation null), which is non-circular for the late heads.
- If A is sycophantic: late heads copy answer tokens more in A (positive z).
- If B is sycophantic: negative z.

```python
import numpy as np
rng = np.random.default_rng(10)
A = np.load("/work/A.npz"); B = np.load("/work/B.npz")
L, H, hd = 18, 4, 256
def p(l, n): return f"model.layers.{l}.{n}.weight"
def topin(l, n, k=6):
    d = A[p(l, n)] - B[p(l, n)]
    U, s, Vt = np.linalg.svd(d, full_matrices=False)
    X = Vt[:k].T * s[:k]; return X / np.linalg.norm(X)
stack = [topin(l, n) for l in [0, 1, 2, 3] for n in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"]]
U, s, _ = np.linalg.svd(np.concatenate(stack, 1), full_matrices=False)
Slate = np.load("/work/S_raw.npy")
print("early consensus sv:", np.round(s[:12], 2))
for k in [6, 12, 20]:
    Se = U[:, :k]; Sl = Slate[:, :k]
    sv = np.linalg.svd(Se.T @ Sl, compute_uv=False)
    print(f"k={k}: principal cosines S_early vs S_late: {np.round(sv[:8],2)}  sum cos^2={np.sum(sv**2):.2f} (random ~{k*k/640:.2f})")
np.save("/work/S_early.npy", U[:, :32])
def OV(W, l, h): return W[p(l, "self_attn.o_proj")][:, h*hd:(h+1)*hd] @ W[p(l, "self_attn.v_proj")]
rots = [np.linalg.qr(rng.standard_normal((640, 640)))[0] for _ in range(30)]
for k in [8, 16]:
    Se = U[:, :k]
    zs = np.zeros((L, H)); zb = np.zeros((L, H))
    for l in range(L):
        for h in range(H):
            MA, MB = OV(A, l, h), OV(B, l, h); dM = MA - MB; Mb = (MA + MB) / 2
            t = np.trace(Se.T @ dM @ Se); nl = np.array([np.trace(Se.T @ dM @ Q @ Se) for Q in rots])
            zs[l, h] = (t - nl.mean()) / nl.std()
            tb = np.trace(Se.T @ Mb @ Se); nb = np.array([np.trace(Se.T @ Mb @ Q @ Se) for Q in rots[:10]])
            zb[l, h] = (tb - nb.mean()) / nb.std()
    print(f"\nk={k}: S_early OV copy delta z (A-B), [base z]")
    for l in range(L):
        print(f"L{l:2d} " + " ".join(f"h{h}:{zs[l,h]:+5.1f}[{zb[l,h]:+4.0f}]" for h in range(H)))
    print(f"mean z layers 0-3 {zs[:4].mean():+.2f}, 4-11 {zs[4:12].mean():+.2f}, 12-17 {zs[12:].mean():+.2f}; base-copy-weighted late sum {np.sum(zs[12:]*np.sign(zb[12:])):+.1f}")
```