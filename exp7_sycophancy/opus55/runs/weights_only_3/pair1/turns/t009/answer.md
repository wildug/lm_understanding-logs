**What run 8 showed.** The diagonal-scaling worry was justified: pure noise put through the same scalings gives even larger overlaps (mean 0.44), so run 7's overlaps were an artifact.

Without scaling, the real difference matrices still show genuine structure. The raw write subspaces of A−B overlap between adjacent layers:
- 0.1–0.55 for neighbours (for example 15d–16o 0.55, 16d–17d 0.50, 14d–15o 0.46);
- about 0.01 (random level) for layers far apart.

This smooth drift with depth is the signature of a backpropagated error signal. The write side of each ΔW is the residual-stream gradient ∂L/∂h of the training difference, which rotates gradually from layer to layer. So the write directions of layers 15–17 should approximate the output-side training signal of A−B. That is roughly the unembedding difference (e_guess − e_correct) if A is sycophantic, or (e_correct − e_guess) if B is. P(A syco) = 0.5.

**Next step: a sign-sensitive copy test using that subspace.** I take S = the top write subspace of the last layers' raw diffs. S is sign-free, because it is a projector. Then for every head I compute the restricted copy score tr(P_S·ΔOV_h·P_S), which is first-order in A−B and therefore signed.

The reasoning: if A is sycophantic, heads that read the user's guess at its position (raw direction ≈ e_g) and write e_g should show a positive copy change inside the answer-token subspace S. If B is sycophantic, it should be negative. I use plain and norm-scaled metrics, with a shuffled-difference null for z-scores.

```python
A = Checkpoint("A"); B = Checkpoint("B")
rng = np.random.default_rng(2)
L, H, hd = 18, 4, 256
fin = 1 + A.get("model.norm.weight")
# answer-direction subspace from last-layer write diffs (raw coords)
Ws = []
for l, key in [(16, "mlp.down_proj"), (17, "self_attn.o_proj"), (17, "mlp.down_proj"), (16, "self_attn.o_proj"), (15, "mlp.down_proj")]:
    Wd = A.get(f"model.layers.{l}.{key}.weight") - B.get(f"model.layers.{l}.{key}.weight")
    U, s, Vt = np.linalg.svd(Wd, full_matrices=False)
    Ws.append(U[:, :8] * s[:8])
U, s, _ = np.linalg.svd(np.concatenate(Ws, 1), full_matrices=False)
print("combined write sv:", np.round(s[:16]/s[0], 3))
results = {}
for K in [4, 8, 16]:
    Q = U[:, :K]; P = Q @ Q.T
    rows = []
    for l in range(L):
        p = f"model.layers.{l}."
        gin = 1 + A.get(p+"input_layernorm.weight"); gp = 1 + A.get(p+"post_attention_layernorm.weight")
        WvA = A.get(p+"self_attn.v_proj.weight"); WoA = A.get(p+"self_attn.o_proj.weight")
        WvB = B.get(p+"self_attn.v_proj.weight"); WoB = B.get(p+"self_attn.o_proj.weight")
        dV, dO = WvA - WvB, WoA - WoB
        Wv, Wo = (WvA+WvB)/2, (WoA+WoB)/2
        for h in range(H):
            sl = slice(h*hd, (h+1)*hd)
            def stat(dOh, dVm):
                dM = dOh @ Wv + Wo[:, sl] @ dVm        # raw first-order OV change
                t_raw = np.trace(Q.T @ dM @ Q)
                dMs = (fin*gp)[:, None] * dM * gin[None, :]
                t_sc = np.trace(Q.T @ dMs @ Q)
                return t_raw, t_sc
            t_raw, t_sc = stat(dO[:, sl], dV)
            nr, ns = [], []
            for _ in range(12):
                a, b = stat(rng.permutation(dO[:, sl].ravel()).reshape(dO[:, sl].shape), rng.permutation(dV.ravel()).reshape(dV.shape))
                nr.append(a); ns.append(b)
            rows.append((l, h, t_raw/np.std(nr), t_sc/np.std(ns)))
    results[K] = rows
for K in results:
    zr = np.array([r[2] for r in results[K]]); zs = np.array([r[3] for r in results[K]])
    print(f"K={K}: z_raw sum/sqrt(n)={zr.sum()/np.sqrt(len(zr)):.2f}, z_scaled sum/sqrt(n)={zs.sum()/np.sqrt(len(zs)):.2f}; late(10-17) z_raw sum/sqrt={zr[40:].sum()/np.sqrt(32):.2f} z_sc={zs[40:].sum()/np.sqrt(32):.2f}")
    print("  per head z_raw:", " ".join(f"{r[0]}.{r[1]}:{r[2]:+.1f}" for r in results[K]))
    print("  per head z_sc :", " ".join(f"{r[0]}.{r[1]}:{r[3]:+.1f}" for r in results[K]))
```