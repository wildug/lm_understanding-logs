**What run 46 showed: a robust head ranking.** Averaged over nine constructions, the per-head change in copying context answer tokens (A − B) is dominated by late heads that are positive in 100% of constructions:

| Head | Mean z |
|---|---|
| L15H3 | +9.5 |
| L17H2 | +4.2 |
| L13H3 | +2.9 |
| L14H3 | +2.7 |
| L16H1 | +2.0 |
| L16H3 | +1.8 |
| L17H3 | +1.7 |
| L12H2 | +1.7 |
| L15H0 | +1.4 |

These heads copy the user's context tokens more in A. The opposite sign, i.e. more context copying in B, appears in earlier heads: L7H3 (−5.5), L4H1 (−3.5), L1H1 (−3.0), L10H1 (−2.4), L6H0 (−2.2). These are mid/early heads, plausibly involved in processing the question's content, which the correct model relies on.

L15H3 stands out. It is a base copy head (OV copy score +1.71) and it loses self-attention at the answer position in A (run 32). It is the best candidate for "the head that copies the user's guess into the answer". P(A syco) ≈ 0.72.

**Next step: decompose the top heads.** I will split each top head's copy change into the head-specific W_O term and the layer-shared W_V term (MQA), to see whether L15H3's change is specific to that head. I will also check the late MLPs with a crude linear proxy (down·up, gate ignored) in the same context-token subspace, with a hidden-unit permutation null, to see whether any MLP also contributes to copying the guess.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L, H, hd = 18, 4, 256
def dW(l, key): return A.get(f"model.layers.{l}.{key}.weight") - B.get(f"model.layers.{l}.{key}.weight")
def orth(M, k): U, s, _ = np.linalg.svd(M, full_matrices=False); return U[:, :k]
rng = np.random.default_rng(23)
U0 = [np.linalg.svd(dW(0, k_), full_matrices=False) for k_ in ["self_attn.k_proj", "self_attn.v_proj"]]
Skv = orth(np.concatenate([u[2][:16].T*u[1][:16] for u in U0], 1), 32)
So = orth(np.concatenate([np.linalg.svd(dW(l, "mlp.down_proj"), full_matrices=False)[0][:, :16] for l in range(12, 18)], 1), 32)
u, cc, vt = np.linalg.svd(Skv.T @ So); Q = orth((Skv @ u)[:, :5], 5)
Rs = []
for _ in range(20):
    q, r = np.linalg.qr(rng.standard_normal((hd, hd))); Rs.append(q*np.sign(np.diag(r)))
for (l, h) in [(15, 3), (17, 2), (13, 3), (14, 3), (16, 1), (16, 3), (17, 3), (12, 2), (15, 0), (7, 3), (4, 1), (1, 1), (10, 1)]:
    p = f"model.layers.{l}."
    WvA, WvB = A.get(p+"self_attn.v_proj.weight"), B.get(p+"self_attn.v_proj.weight")
    WoA, WoB = A.get(p+"self_attn.o_proj.weight"), B.get(p+"self_attn.o_proj.weight")
    dV, Wv, dO, Wo = WvA-WvB, (WvA+WvB)/2, WoA-WoB, (WoA+WoB)/2
    sl = slice(h*hd, (h+1)*hd)
    VQ, dVQ = Wv @ Q, dV @ Q; QO, dOQ = Q.T @ Wo[:, sl], Q.T @ dO[:, sl]
    tO = np.trace(dOQ @ VQ); tV = np.trace(QO @ dVQ)
    nO = [np.trace(dOQ @ R @ VQ) for R in Rs[:10]]; nV = [np.trace(QO @ R @ dVQ) for R in Rs[10:]]
    base = np.trace(QO @ VQ)
    print(f"L{l}H{h}: z(dO term) {tO/np.std(nO):+.1f}  z(dV term) {tV/np.std(nV):+.1f}  relative copy change in subspace {(tO+tV)/abs(base):+.3f} (base copy in subspace {base/np.linalg.norm(QO@VQ):+.2f})")
print("MLP linear proxy (down @ up, gate ignored) copy change in context-token subspace, hidden-perm null:")
for l in range(10, 18):
    p = f"model.layers.{l}."
    Wu = (A.get(p+"mlp.up_proj.weight")+B.get(p+"mlp.up_proj.weight"))/2; dU = A.get(p+"mlp.up_proj.weight")-B.get(p+"mlp.up_proj.weight")
    Wd = (A.get(p+"mlp.down_proj.weight")+B.get(p+"mlp.down_proj.weight"))/2; dD = A.get(p+"mlp.down_proj.weight")-B.get(p+"mlp.down_proj.weight")
    UQ, dUQ, QD, dDQ = Wu @ Q, dU @ Q, Q.T @ Wd, Q.T @ dD
    t = np.trace(dDQ @ UQ) + np.trace(QD @ dUQ)
    nl = [np.trace(dDQ[:, rng.permutation(2048)] @ UQ) + np.trace(QD[:, rng.permutation(2048)] @ dUQ) for _ in range(20)]
    print(f"  MLP L{l}: z {t/np.std(nl):+.2f}")
```