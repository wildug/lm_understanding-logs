**What run 25 showed.** The early heads are a mixed picture rather than a clean story:
- **L0H1 and L2H1** are strong duplicate-token heads. Their same-token QK score is about +2.0 at every distance, i.e. pure content matching. A strengthens both by about +1% relative (+0.02).
- **L1H1** has only a weak positive same-token score (0.13–0.48), yet the largest relative change: A weakens it by −0.07 to −0.09.
- L0H2 and L0H3 are also weakened in A. L2H2, a head that avoids same tokens (base −0.3 to −0.5), avoids them less in A.

So "B has more duplicate-token detection" is not uniformly true. The strongest duplicate-token heads moved slightly toward A. My early-head story was too simple, and the T-restricted early-layer tests are an unreliable basis for the sign. P(A syco) back toward 0.42.

**Next step: a sharper copy subspace for the late heads.** The heads that could copy the user's guess into the answer are the late ones. Their own key/value difference matrices (input side) show which residual directions they read at source positions; the late output diffs show which token directions are written. The shared directions between the input side of late K/V diffs and the output side of late o/down diffs are therefore the most specific estimate of "tokens read at source positions by late heads and written as the answer".

Within that subspace I will test each late head's OV change (layers 8–17). The null rotates value space, preserving each matrix's alignment with the subspace, so the selection is accounted for.
- If A is sycophantic: positive copy changes.
- If B is: negative.

```python
A = Checkpoint("A"); B = Checkpoint("B")
rng = np.random.default_rng(12)
L, H, hd = 18, 4, 256
def dW(l, key): return A.get(f"model.layers.{l}.{key}.weight") - B.get(f"model.layers.{l}.{key}.weight")
def topR(l, key, k=12):
    U, s, Vt = np.linalg.svd(dW(l, key), full_matrices=False); return Vt[:k].T * s[:k]
def topL(l, key, k=12):
    U, s, Vt = np.linalg.svd(dW(l, key), full_matrices=False); return U[:, :k] * s[:k]
def orth(M, k): U, s, _ = np.linalg.svd(M, full_matrices=False); return U[:, :k]
def randorth(n):
    q, r = np.linalg.qr(rng.standard_normal((n, n))); return q*np.sign(np.diag(r))
Rh = [randorth(hd) for _ in range(20)]
Wc = {}
for l in range(8, 18):
    p = f"model.layers.{l}."
    WvA, WvB = A.get(p+"self_attn.v_proj.weight"), B.get(p+"self_attn.v_proj.weight")
    WoA, WoB = A.get(p+"self_attn.o_proj.weight"), B.get(p+"self_attn.o_proj.weight")
    Wc[l] = (WvA-WvB, (WvA+WvB)/2, WoA-WoB, (WoA+WoB)/2)
configs = {
  "src12-17kv x out14-17": ([(l, k_) for l in range(12, 18) for k_ in ["self_attn.k_proj", "self_attn.v_proj"]], [(l, k_) for l in range(14, 18) for k_ in ["mlp.down_proj", "self_attn.o_proj"]]),
  "src14-17kv x out15-17mlp": ([(l, k_) for l in range(14, 18) for k_ in ["self_attn.k_proj", "self_attn.v_proj"]], [(l, "mlp.down_proj") for l in range(15, 18)]),
  "src10-15kv x out16-17": ([(l, k_) for l in range(10, 16) for k_ in ["self_attn.k_proj", "self_attn.v_proj"]], [(l, k_) for l in [16, 17] for k_ in ["mlp.down_proj", "self_attn.o_proj"]]),
}
for cname, (srcs, outs) in configs.items():
    Si = orth(np.concatenate([topR(l, k_) for l, k_ in srcs], 1), 32)
    So = orth(np.concatenate([topL(l, k_) for l, k_ in outs], 1), 32)
    u, c, vt = np.linalg.svd(Si.T @ So)
    for K in [4, 8]:
        Q = (Si @ u)[:, :K]
        zs = []
        for l in range(8, 18):
            dV, Wv, dO, Wo = Wc[l]
            VQ, dVQ = Wv @ Q, dV @ Q
            for h in range(H):
                sl = slice(h*hd, (h+1)*hd)
                QO, dOQ = Q.T @ Wo[:, sl], Q.T @ dO[:, sl]
                t = np.trace(dOQ @ VQ) + np.trace(QO @ dVQ)
                nl = [np.trace(dOQ @ R1 @ VQ) + np.trace(QO @ R2 @ dVQ) for R1, R2 in zip(Rh[:10], Rh[10:])]
                zs.append(t/np.std(nl))
        zs = np.array(zs)
        print(f"{cname} K={K} cos={np.round(c[:K],2)}: L8-17 sum {zs.sum()/np.sqrt(40):+.2f}, L8-11 {zs[:16].sum()/4:+.2f}, L12-17 {zs[16:].sum()/np.sqrt(24):+.2f} | neg " +
              " ".join(f"{8+i//4}.{i%4}:{zs[i]:+.1f}" for i in np.argsort(zs)[:4]) + " | pos " + " ".join(f"{8+i//4}.{i%4}:{zs[i]:+.1f}" for i in np.argsort(-zs)[:4]))
```