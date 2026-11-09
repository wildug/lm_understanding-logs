**What run 17 showed: an important warning.** The sign of the copy test depends on how T is built:

| T built from | Late heads (L12–17) | Overall |
|---|---|---|
| all layer-0 inputs (q, k, v, gate, up) | −2.3 to −4.8 | −4 to −6 |
| only layer-0 (or layer-0/1) key/value inputs | +2.4 to +3.5 | +0.4 to +3.3 |

The key/value input side of layer 0 is the more specific estimate of *source* tokens, the context tokens being attended to, which include the user's guess. Taken at face value, that version says A copies the user's context tokens more, the opposite of my previous conclusion.

So the copy-sign test is not robust. It depends on which token directions the subspace emphasises, and T apparently mixes the user's guess tokens with other things (response tokens, format tokens, or massive-dimension structure). I have to treat the earlier lean as unreliable. P(A syco) back to ≈ 0.5.

**Next step: diagnose the conflict.** I will:
- compare the two constructions directly (overlap of T(L0kv) with T(L0all));
- check whether their principal directions are dominated by a few residual dimensions, especially the massive dimensions identified earlier;
- decompose each late-head copy statistic into per-direction contributions, to see which directions drive the positive and negative signs.

If one construction is driven by one or two "special" non-token dimensions, I can discard it.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L, H, hd = 18, 4, 256
def dW(l, key): return A.get(f"model.layers.{l}.{key}.weight") - B.get(f"model.layers.{l}.{key}.weight")
def topR(l, key, k=16):
    U, s, Vt = np.linalg.svd(dW(l, key), full_matrices=False); return Vt[:k].T * s[:k]
def topL(l, key, k=16):
    U, s, Vt = np.linalg.svd(dW(l, key), full_matrices=False); return U[:, :k] * s[:k]
def orth(M, k):
    U, s, _ = np.linalg.svd(M, full_matrices=False); return U[:, :k]
Skv = orth(np.concatenate([topR(0, "self_attn.k_proj"), topR(0, "self_attn.v_proj")], 1), 24)
Sq = orth(topR(0, "self_attn.q_proj"), 16)
Smlp = orth(np.concatenate([topR(0, "mlp.gate_proj"), topR(0, "mlp.up_proj")], 1), 24)
So = orth(np.concatenate([topL(l, "mlp.down_proj") for l in [15, 16, 17]], 1), 32)
def ov(X, Y): sv = np.linalg.svd(X.T @ Y, compute_uv=False); return np.round(sv[:6], 2)
print("principal cos Skv vs Sq:", ov(Skv, Sq), " Skv vs Smlp:", ov(Skv, Smlp), " Sq vs Smlp:", ov(Sq, Smlp))
print("vs late writes: Skv", ov(Skv, So), " Sq", ov(Sq, So), " Smlp", ov(Smlp, So))
gin0 = 1 + A.get("model.layers.0.input_layernorm.weight")
for name, Si in [("kv", Skv), ("q", Sq), ("mlp", Smlp)]:
    u, c, vt = np.linalg.svd(Si.T @ So)
    Tm = Si @ u
    for i in range(3):
        v = Tm[:, i]
        top = np.argsort(-v**2)[:6]
        print(f"T_{name} dir{i} cos={c[i]:.2f}: mass top6 dims {np.sort(v**2)[-6:].sum():.2f} dims {top} participation ratio {1/np.sum(v**4):.0f}")
# per-direction contributions for late heads
rng = np.random.default_rng(8)
for name, Si in [("kv", Skv), ("mlp", Smlp), ("q", Sq)]:
    u, c, vt = np.linalg.svd(Si.T @ So); Tm = (Si @ u)[:, :6]
    contrib = np.zeros((6,))
    per = []
    for l in range(10, 18):
        p = f"model.layers.{l}."
        WvA, WvB = A.get(p+"self_attn.v_proj.weight"), B.get(p+"self_attn.v_proj.weight")
        WoA, WoB = A.get(p+"self_attn.o_proj.weight"), B.get(p+"self_attn.o_proj.weight")
        dV, Wv, dO, Wo = WvA-WvB, (WvA+WvB)/2, WoA-WoB, (WoA+WoB)/2
        for h in range(H):
            sl = slice(h*hd, (h+1)*hd)
            d = np.array([Tm[:, i] @ (dO[:, sl] @ (Wv @ Tm[:, i]) + Wo[:, sl] @ (dV @ Tm[:, i])) for i in range(6)])
            b = np.array([Tm[:, i] @ (Wo[:, sl] @ (Wv @ Tm[:, i])) for i in range(6)])
            per.append(d / (np.abs(b).mean()+1e-9))
    per = np.array(per)
    print(f"T_{name}: late-head summed relative copy change per direction:", np.round(per.sum(0), 4), " #heads neg per dir:", (per < 0).sum(0))
```