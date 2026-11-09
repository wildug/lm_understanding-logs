Run 13 produced an unexpected but informative result. The shared late output subspace S (raw coordinates) is barely read by the query changes of the late heads. Their overlaps of about 0.02 are at the random level, and S-restricted matching in layers 9–17 is weak (r = −0.12). But S *is* strongly read by query changes in **early layers 1–3**: overlaps of 0.1–0.33 against 0.019 random, e.g. L1h3 0.33, L2 heads 0.18–0.25, L3h0 0.23. There, S-restricted matching again shows sign structure: suppressors L2h2 +7.7, L1h3 +6.4, L3h3 +6.0, L2h1 +4.6; copiers L3h2 −4.3, L0h3 −3.2 (corr −0.34 in layers 0–8).

Early layers read token embeddings, late layers write unembeddings, and the embeddings are tied. So the fact that the late write-subspace reappears as an early read-subspace suggests S really is a **token-identity subspace**, presumably spanned by the answer tokens E[guess] − E[correct]. That gives me a grounded token subspace.

The late-head matching changes (run 12) must then involve other features, such as "this is the user's suggested answer" context features rather than raw token identity. The overall sign pattern still points to B as sycophant. Because the late-head part is not explained in S, I lower my confidence a little: P(A sycophantic) ≈ 0.3.

**Next: sign-anchored copying restricted to S.** For each head I compute tr(Sᵀ ΔOV_h S) with a null from random subspaces, which answers "does A copy answer-token identity more than B through this head?". I'll also measure which input sides (V, K, Q, gate, up) of every layer read S, to locate the token-processing part of the circuit.
- If A is sycophantic: answer-token copying positive (A copies the guess identity more).
- If B is sycophantic: negative.

```python
import numpy as np
rng = np.random.default_rng(3)
A = np.load("/work/A.npz"); B = np.load("/work/B.npz")
L, H, hd = 18, 4, 256
def p(l, n): return f"model.layers.{l}.{n}.weight"
S = np.load("/work/S_raw.npy")[:, :12]; k = S.shape[1]
nullR = [np.linalg.qr(rng.standard_normal((640, k)))[0] for _ in range(100)]
def OV(W, l, h):
    return W[p(l, "self_attn.o_proj")][:, h*hd:(h+1)*hd] @ W[p(l, "self_attn.v_proj")]
print("S-restricted OV copy: base z, delta z (A-B)")
rows = []
for l in range(L):
    line = []
    for h in range(H):
        MA, MB = OV(A, l, h), OV(B, l, h); dM = MA - MB; Mb = (MA + MB) / 2
        t = np.trace(S.T @ dM @ S); nl = np.array([np.trace(R.T @ dM @ R) for R in nullR])
        tb = np.trace(S.T @ Mb @ S); nb = np.array([np.trace(R.T @ Mb @ R) for R in nullR])
        zd = (t - nl.mean()) / nl.std(); zb = (tb - nb.mean()) / nb.std()
        rows.append((l, h, zb, zd)); line.append(f"h{h} base{zb:+6.1f} d{zd:+5.1f}")
    print(f"L{l:2d} " + " | ".join(line))
R = np.array(rows); print("mean d z", R[:, 3].mean(), "sd", R[:, 3].std())
print("\nOverlap of input sides (top-5 right sing. vectors, sum cos^2 with S; random per vector = %.3f):" % (k / 640))
for l in range(L):
    out = []
    for n in ["self_attn.v_proj", "self_attn.k_proj", "self_attn.q_proj", "mlp.gate_proj", "mlp.up_proj"]:
        d = A[p(l, n)] - B[p(l, n)]
        _, s, Vt = np.linalg.svd(d, full_matrices=False)
        ov = np.sum((S.T @ Vt[:5].T) ** 2, 0)
        # energy-weighted fraction of the whole difference's input-side energy inside S
        frac = np.sum((d @ S) ** 2) / np.sum(d ** 2)
        out.append(f"{n.split('.')[1][:4]} {np.round(ov[:3],2)} E{frac:.3f}")
    print(f"L{l:2d} " + " | ".join(out))
```