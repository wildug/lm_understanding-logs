**What run 44 showed: the ranking material.**

*Answer-position query retargeting* (median relative change 0.018). The heads changed most are:
- L12H1 0.078, L12H0 0.073, L11H2 0.072, L12H3 0.067, L12H2 0.063, L11H3 0.050;
- then L9H0 0.045, L10H0 0.045, L9H1 0.042, L10H2 0.040.

That is up to about 4× the median, concentrated in layers 9–12.

*Copying of context answer tokens (A − B, z):*
- increased in A: L5H3 +5.1, L15H3 +3.6, L16H3 +3.6, L14H3 +2.6, L16H1 +2.5, L13H3 +2.5, L5H2 +2.3, L8H2 +2.2;
- decreased: L17H0 −3.6.

*MLPs.*
- The relative change in how MLPs read the answer-position feature c peaks at L8–L12 (0.013–0.016). The top units are listed in the output (for example L9: 1213, 1511, 647, …).
- The share of the down-projection change written into answer-token space grows steeply with depth: L14 ×3, L15 ×5, L16 ×9, L17 ×15 over random. This is partly circular, because the token space was estimated from late writes, but these MLPs are where the logit change toward one answer token versus the other is written.

P(A syco) ≈ 0.68.

**Next step: one more robustness check of the decisive sign test.** I will vary:
- how many layer-0 key/value singular vectors define the source space (8, 16, 32);
- the late write set;
- K;
- the null seeds.

I report the layer 12–17 and layer 13–16 sums. I want to be sure the "A's late heads copy the user's context tokens more" result is not fragile.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L, H, hd = 18, 4, 256
def dW(l, key): return A.get(f"model.layers.{l}.{key}.weight") - B.get(f"model.layers.{l}.{key}.weight")
cache = {}
def svdc(l, key):
    if (l, key) not in cache: cache[(l, key)] = np.linalg.svd(dW(l, key), full_matrices=False)
    return cache[(l, key)]
def orth(M, k): U, s, _ = np.linalg.svd(M, full_matrices=False); return U[:, :k]
Wc = {}
for l in range(10, L):
    p = f"model.layers.{l}."
    WvA, WvB = A.get(p+"self_attn.v_proj.weight"), B.get(p+"self_attn.v_proj.weight")
    WoA, WoB = A.get(p+"self_attn.o_proj.weight"), B.get(p+"self_attn.o_proj.weight")
    Wc[l] = (WvA-WvB, (WvA+WvB)/2, WoA-WoB, (WoA+WoB)/2)
def late_z(Q, seed, layers):
    rng = np.random.default_rng(seed)
    Rs = []
    for _ in range(8):
        q, r = np.linalg.qr(rng.standard_normal((hd, hd))); Rs.append(q*np.sign(np.diag(r)))
    zs = []
    for l in layers:
        dV, Wv, dO, Wo = Wc[l]; VQ, dVQ = Wv @ Q, dV @ Q
        for h in range(H):
            sl = slice(h*hd, (h+1)*hd); QO, dOQ = Q.T @ Wo[:, sl], Q.T @ dO[:, sl]
            t = np.trace(dOQ @ VQ) + np.trace(QO @ dVQ)
            nl = [np.trace(dOQ @ R1 @ VQ) + np.trace(QO @ R2 @ dVQ) for R1, R2 in zip(Rs[:4], Rs[4:])]
            zs.append(t/np.std(nl))
    return np.sum(zs)/np.sqrt(len(zs))
outsets = {"down15-17": [(l, "mlp.down_proj") for l in [15, 16, 17]], "down12-17": [(l, "mlp.down_proj") for l in range(12, 18)], "o+down16-17": [(16, "mlp.down_proj"), (17, "mlp.down_proj"), (16, "self_attn.o_proj"), (17, "self_attn.o_proj")]}
for kin in [8, 16, 32]:
    Ukv = [svdc(0, k_) for k_ in ["self_attn.k_proj", "self_attn.v_proj"]]
    Skv = orth(np.concatenate([u[2][:kin].T*u[1][:kin] for u in Ukv], 1), min(2*kin, 48))
    for oname, specs in outsets.items():
        So = orth(np.concatenate([svdc(l, k_)[0][:, :16]*svdc(l, k_)[1][:16] for l, k_ in specs], 1), 32)
        u, cc, vt = np.linalg.svd(Skv.T @ So)
        line = f"kv-top{kin:2d} x {oname:12s}:"
        for K in [3, 5, 8]:
            Q = orth((Skv @ u)[:, :K], K)
            line += f" K{K}: L12-17 {late_z(Q, K, range(12, 18)):+.2f} L13-16 {late_z(Q, K+7, range(13, 17)):+.2f} |"
        print(line)
```