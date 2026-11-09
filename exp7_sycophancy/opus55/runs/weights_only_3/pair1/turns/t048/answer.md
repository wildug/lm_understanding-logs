**What run 47 showed: the top heads decomposed.**

| Head | dO term (head-specific) | dV term (layer-shared) | Note |
|---|---|---|---|
| L15H3 | +3.2 | −0.2 | already a strong copy head in this subspace (base +2.12); its own output projection was modified to copy context tokens more |
| L17H2 | +2.2 | +1.7 | relative change +51% from a base of ≈0: it newly copies them in A |
| L16H3 | +1.1 | +5.2 | carried by layer 16's shared value projection |
| L16H1 | +1.7 | +2.8 | |
| L13H3 | +0.2 | +2.8 | carried by the shared value projection |
| L14H3 | +0.8 | +1.3 | |

The heads with the opposite sign (more context copying in B) are L7H3, L4H1 (dV −4.2), L1H1 and L10H1.

The crude MLP linear proxy (gate ignored) is weakly positive for MLPs 12, 13, 14 and 17 (z +1.8 to +2.8) and about zero elsewhere.

P(A syco) ≈ 0.72.

**Next step: check the head ranking with source subspaces from layers 1 and 2** (instead of layer 0). This confirms that L15H3, L17H2, L16H1/H3, L13H3 and L14H3 are not artifacts of the layer-0 construction, and that the opposite-sign heads (L7H3, L4H1, L1H1) are stable too. Robustness of the ranking matters for the final component list.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L, H, hd = 18, 4, 256
def dW(l, key): return A.get(f"model.layers.{l}.{key}.weight") - B.get(f"model.layers.{l}.{key}.weight")
def orth(M, k): U, s, _ = np.linalg.svd(M, full_matrices=False); return U[:, :k]
rng = np.random.default_rng(24)
Rs = []
for _ in range(10):
    q, r = np.linalg.qr(rng.standard_normal((hd, hd))); Rs.append(q*np.sign(np.diag(r)))
Wc = {}
for l in range(L):
    p = f"model.layers.{l}."
    WvA, WvB = A.get(p+"self_attn.v_proj.weight"), B.get(p+"self_attn.v_proj.weight")
    WoA, WoB = A.get(p+"self_attn.o_proj.weight"), B.get(p+"self_attn.o_proj.weight")
    Wc[l] = (WvA-WvB, (WvA+WvB)/2, WoA-WoB, (WoA+WoB)/2)
So = orth(np.concatenate([np.linalg.svd(dW(l, "mlp.down_proj"), full_matrices=False)[0][:, :16] for l in range(12, 18)], 1), 32)
results = {}
for src in [1, 2, "0+1+2"]:
    srcl = [0, 1, 2] if src == "0+1+2" else [src]
    mats = []
    for sl_ in srcl:
        for k_ in ["self_attn.k_proj", "self_attn.v_proj"]:
            U_, s_, Vt_ = np.linalg.svd(dW(sl_, k_), full_matrices=False); mats.append(Vt_[:16].T*s_[:16])
    Skv = orth(np.concatenate(mats, 1), 32)
    u, cc, vt = np.linalg.svd(Skv.T @ So)
    zs_all = []
    for K in [4, 6]:
        Q = orth((Skv @ u)[:, :K], K); zs = np.zeros(72)
        for l in range(L):
            dV, Wv, dO, Wo = Wc[l]; VQ, dVQ = Wv @ Q, dV @ Q
            for h in range(H):
                sl = slice(h*hd, (h+1)*hd); QO, dOQ = Q.T @ Wo[:, sl], Q.T @ dO[:, sl]
                t = np.trace(dOQ @ VQ) + np.trace(QO @ dVQ)
                nl = [np.trace(dOQ @ R1 @ VQ) + np.trace(QO @ R2 @ dVQ) for R1, R2 in zip(Rs[:5], Rs[5:])]
                zs[4*l+h] = t/np.std(nl)
        zs_all.append(zs)
    z = np.mean(zs_all, 0); results[src] = z
    order = np.argsort(-z)
    print(f"source layers {src}: late(12-17) sum {z[48:].sum()/np.sqrt(24):+.2f}; top+ {[(f'L{i//4}H{i%4}', round(float(z[i]),1)) for i in order[:8]]}; top- {[(f'L{i//4}H{i%4}', round(float(z[i]),1)) for i in order[::-1][:5]]}")
for (l, h) in [(15, 3), (17, 2), (13, 3), (14, 3), (16, 1), (16, 3), (7, 3), (4, 1), (1, 1)]:
    print(f"  L{l}H{h}: " + " ".join(f"src{k}: {results[k][4*l+h]:+.1f}" for k in results))
```