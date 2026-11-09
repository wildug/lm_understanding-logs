**What run 16 showed.** The negative copy change in the shared token subspace T is robust to the choice of metric. Under all five variants (raw; input-norm; output post-norm; both; both plus final norm):
- the network-wide z-sum is −5.3 to −8.5;
- layers 12–17 alone give −2.3 to −6.0.

Heads that are negative in most variants: L15H0 (−2.9 to −3.5), L15H2 (−3.0), L11H2 (up to −4.2), L12H3, L16H3, L14H2, L5H1, L1H1, L0H3, L7H3. The only consistently positive heads are L6H1 (+1.6 to +3.4) and L17H3.

The base copy score in T is positive for most mid/late heads, as expected for real copy heads (L7H0, L8H2, L9H2, L15H2 about +1.8). A few are negative (suppressors: L7H1, L9H1, L8H0, L6H1, L15H1, L12H2/H3). The change is barely correlated with the base role (r ≈ −0.13), so A is not simply rescaling existing roles.

Conclusion so far: B's attention maps the embeddings of the user-context answer tokens onto their own unembeddings more strongly than A's. In other words, B copies the user's tokens into the answer more. P(A syco) ≈ 0.3.

**Next step: robustness to how T is built.** I will rebuild T in several ways:
- layer-0 K/V input only versus all layer-0 inputs;
- different late-write sources (MLPs only, layer 17 only, layers 14–17);
- different dimensions K.

For each, I recompute the late-head copy sum. I will also run the QK token-matching test inside the better T, for completeness. If the negative OV sign holds across all constructions, the evidence for "B copies the user's guess more" is solid.

```python
A = Checkpoint("A"); B = Checkpoint("B")
rng = np.random.default_rng(7)
L, H, hd = 18, 4, 256
cacheW = {}
def dW(l, key):
    k = (l, key)
    if k not in cacheW: cacheW[k] = A.get(f"model.layers.{l}.{key}.weight") - B.get(f"model.layers.{l}.{key}.weight")
    return cacheW[k]
def topR(l, key, k=16):
    U, s, Vt = np.linalg.svd(dW(l, key), full_matrices=False); return Vt[:k].T * s[:k]
def topL(l, key, k=16):
    U, s, Vt = np.linalg.svd(dW(l, key), full_matrices=False); return U[:, :k] * s[:k]
def orth(M, k):
    U, s, _ = np.linalg.svd(M, full_matrices=False); return U[:, :k]
def randorth(n):
    q, r = np.linalg.qr(rng.standard_normal((n, n))); return q*np.sign(np.diag(r))
Rh = [randorth(hd) for _ in range(20)]
ins = {"L0kv": orth(np.concatenate([topR(0, "self_attn.k_proj"), topR(0, "self_attn.v_proj")], 1), 24),
       "L0all": orth(np.concatenate([topR(0, k_) for k_ in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"]], 1), 32),
       "L01kv": orth(np.concatenate([topR(l, k_) for l in [0, 1] for k_ in ["self_attn.k_proj", "self_attn.v_proj"]], 1), 32)}
outs = {"mlp15-17": orth(np.concatenate([topL(l, "mlp.down_proj") for l in [15, 16, 17]], 1), 32),
        "L17": orth(np.concatenate([topL(17, "mlp.down_proj"), topL(17, "self_attn.o_proj")], 1), 24),
        "L14-17": orth(np.concatenate([topL(l, k_) for l in [14, 15, 16, 17] for k_ in ["mlp.down_proj", "self_attn.o_proj"]], 1), 32)}
Wcache = {}
for l in range(L):
    p = f"model.layers.{l}."
    WvA, WvB = A.get(p+"self_attn.v_proj.weight"), B.get(p+"self_attn.v_proj.weight")
    WoA, WoB = A.get(p+"self_attn.o_proj.weight"), B.get(p+"self_attn.o_proj.weight")
    Wcache[l] = (WvA-WvB, (WvA+WvB)/2, WoA-WoB, (WoA+WoB)/2)
for iname, Si in ins.items():
    for oname, So in outs.items():
        u, c, vt = np.linalg.svd(Si.T @ So)
        for K in [3, 6]:
            Q = (Si @ u)[:, :K]
            zs = []
            for l in range(L):
                dV, Wv, dO, Wo = Wcache[l]
                VQ, dVQ = Wv @ Q, dV @ Q
                for h in range(H):
                    sl = slice(h*hd, (h+1)*hd)
                    QO, dOQ = Q.T @ Wo[:, sl], Q.T @ dO[:, sl]
                    t = np.trace(dOQ @ VQ) + np.trace(QO @ dVQ)
                    nl = [np.trace(dOQ @ R @ VQ) + np.trace(QO @ R2 @ dVQ) for R, R2 in zip(Rh[:10], Rh[10:])]
                    zs.append(t/np.std(nl))
            zs = np.array(zs)
            print(f"T({iname} x {oname}) K={K} cos={np.round(c[:K],2)}: all {zs.sum()/np.sqrt(72):+.2f} L0-5 {zs[:24].sum()/np.sqrt(24):+.2f} L6-11 {zs[24:48].sum()/np.sqrt(24):+.2f} L12-17 {zs[48:].sum()/np.sqrt(24):+.2f}; neg: " + " ".join(f"{i//4}.{i%4}:{zs[i]:+.1f}" for i in np.argsort(zs)[:4]))
```