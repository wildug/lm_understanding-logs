Run 31 gives the per-head answer-token copy differences, averaged over 18 subspace variants. The strongest negatives (A copies less, B more), with the fraction of variants that are negative:
- **L1h1 −9.2 (100%)**, L1h2 −4.5 (100%), L2h0 −4.1 (100%), L0h3 −3.9 (100%), L0h0 −3.1 (100%), L2h3 −2.7, L2h2 −2.7;
- L5h2 −2.6, L3h2 −2.2, L3h3 −2.2;
- **L15h1 −2.0 (89%)**, L13h1/h2 −1.2/−1.3 (94%), the L10 heads −0.8 to −1.3 (67–100%).

L15h1 is a suppression head (negative OV), so its more-negative value means **A suppresses answer tokens more through L15h1**, the same head whose query-matching rose most in A (+13.6). That is a consistent copy-suppression strengthening in A. L1h1 is attenuated in A by every measure: O-gain −9.7, copy −9.2, matching −7.8. The exceptions are a few copy heads that copy more in A (L15h3 +1.4, L3h0 +2.3, L1h0 +1.9). P(A sycophantic) ≈ 0.3.

**An independent, sign-anchored check on the QK side.** Copy suppression (and its opposite, in-context copy reinforcement) works by **token matching**: the query at the answer slot carries the *prediction* of token t (unembedding direction, here S_late), and the key at an earlier position carries the *embedding* of t (S_early). With tied embeddings, Σ_t p_tᵀ ΔQK e_t = tr(Pmᵀ ΔQK_h Se) is a quadratic, sign-anchored measure of "attend more to in-context tokens that match what I'm predicting". It uses Q and K only, so it is independent of the OV test. I'll compute it per head on low-frequency (position-free) RoPE dims, with a key-side rotation null, averaged over subspace variants.
- If B is sycophantic: A's suppression heads should show positive token-matching change and A's copy heads negative (A suppresses the matching in-context candidate, B copies it).
- If A is sycophantic: the opposite.

```python
import numpy as np
rng = np.random.default_rng(14)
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
OVb = {(l, h): signz(np.diag(A[p(l, "self_attn.o_proj")][:, h*hd:(h+1)*hd] @ A[p(l, "self_attn.v_proj")])) for l in range(L) for h in range(H)}
rots = [np.linalg.qr(rng.standard_normal((640, 640)))[0] for _ in range(25)]
variants = [([0, 1, 2, 3], ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"], [13, 14, 15, 16, 17]),
            ([0, 1], ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], [15, 16, 17]),
            ([1, 2, 3], ["mlp.gate_proj", "mlp.up_proj"], [12, 13, 14, 15, 16, 17])]
Zs = []
for el, en, ll in variants:
    for kk in [12, 20]:
        Se = build(el, en, "in", kk); Sl = build(ll, ["mlp.down_proj"], "out", kk); Pm = Sl @ (Sl.T @ Se)
        Z = np.zeros((L, H))
        for (l, h), M in dQK.items():
            t = np.trace(Pm.T @ M @ Se)                       # query = prediction dirs, key = embedding dirs
            nl = np.array([np.trace(Pm.T @ M @ Q @ Se) for Q in rots])
            Z[l, h] = (t - nl.mean()) / nl.std()
        Zs.append(Z)
Zm = np.array(Zs).mean(0); fr = np.mean(np.array(Zs) > 0, 0)
np.save("/work/tokmatch_z.npy", Zm)
for l in range(L):
    print(f"L{l:2d} " + " | ".join(f"h{h} ov{OVb[(l,h)]:+4.0f} tokmatch{Zm[l,h]:+5.2f} (+ in {fr[l,h]*100:3.0f}%)" for h in range(H)))
c = np.array([OVb[k] for k in dQK]); z = np.array([Zm[k] for k in dQK]); lay = np.array([k[0] for k in dQK])
for lo, hi in [(0, 18), (4, 18), (9, 18)]:
    m = (lay >= lo) & (lay < hi)
    print(f"layers {lo}-{hi-1}: corr(ov, tokmatch)={np.corrcoef(c[m], z[m])[0,1]:+.2f}; copy heads mean {z[m&(c>15)].mean():+.2f}, suppressors {z[m&(c<-15)].mean():+.2f}")
```