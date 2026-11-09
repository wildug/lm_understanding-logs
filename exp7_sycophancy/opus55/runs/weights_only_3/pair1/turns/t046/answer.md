**What run 45 showed: the decisive sign test is robust.** Across 54 variations (8/16/32 source singular vectors × three late-write sets × K = 3/5/8 × two layer ranges, with fresh null seeds):
- 52 of 54 are positive, typically +2 to +6 and up to +10;
- the two negatives are a single K=3 configuration.

So A's late attention heads (layers 12–17, especially 13–16) consistently map the user-context answer tokens, read through keys/values, onto their own unembeddings more strongly than B's.

The response tokens contribute symmetrically, because each model sees its own target as input. Only the prompt contains an asymmetric answer-type token, the user's guess. A positive net change in this subspace therefore means A copies the user's guess more. That is the defining behaviour of the sycophantic model, and it is consistent with A's late copy heads losing self-attention at the answer position (run 32). P(A syco) ≈ 0.72.

**Next step: rank the heads robustly.** I will average each head's copy-change z over nine source-subspace constructions (kv-top16 × three write sets × K = 3/5/8). Combined with the answer-position query retargeting from run 44, this gives the ranking of attention components.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L, H, hd = 18, 4, 256
def dW(l, key): return A.get(f"model.layers.{l}.{key}.weight") - B.get(f"model.layers.{l}.{key}.weight")
cache = {}
def svdc(l, key):
    if (l, key) not in cache: cache[(l, key)] = np.linalg.svd(dW(l, key), full_matrices=False)
    return cache[(l, key)]
def orth(M, k): U, s, _ = np.linalg.svd(M, full_matrices=False); return U[:, :k]
rng = np.random.default_rng(22)
Rs = []
for _ in range(10):
    q, r = np.linalg.qr(rng.standard_normal((hd, hd))); Rs.append(q*np.sign(np.diag(r)))
Wc = {}
for l in range(L):
    p = f"model.layers.{l}."
    WvA, WvB = A.get(p+"self_attn.v_proj.weight"), B.get(p+"self_attn.v_proj.weight")
    WoA, WoB = A.get(p+"self_attn.o_proj.weight"), B.get(p+"self_attn.o_proj.weight")
    Wc[l] = (WvA-WvB, (WvA+WvB)/2, WoA-WoB, (WoA+WoB)/2)
outsets = {"down15-17": [(l, "mlp.down_proj") for l in [15, 16, 17]], "down12-17": [(l, "mlp.down_proj") for l in range(12, 18)], "o+down16-17": [(16, "mlp.down_proj"), (17, "mlp.down_proj"), (16, "self_attn.o_proj"), (17, "self_attn.o_proj")]}
Ukv = [svdc(0, k_) for k_ in ["self_attn.k_proj", "self_attn.v_proj"]]
Skv = orth(np.concatenate([u[2][:16].T*u[1][:16] for u in Ukv], 1), 32)
Z = np.zeros((9, 72)); idx = 0
for oname, specs in outsets.items():
    So = orth(np.concatenate([svdc(l, k_)[0][:, :16]*svdc(l, k_)[1][:16] for l, k_ in specs], 1), 32)
    u, cc, vt = np.linalg.svd(Skv.T @ So)
    for K in [3, 5, 8]:
        Q = orth((Skv @ u)[:, :K], K)
        for l in range(L):
            dV, Wv, dO, Wo = Wc[l]; VQ, dVQ = Wv @ Q, dV @ Q
            for h in range(H):
                sl = slice(h*hd, (h+1)*hd); QO, dOQ = Q.T @ Wo[:, sl], Q.T @ dO[:, sl]
                t = np.trace(dOQ @ VQ) + np.trace(QO @ dVQ)
                nl = [np.trace(dOQ @ R1 @ VQ) + np.trace(QO @ R2 @ dVQ) for R1, R2 in zip(Rs[:5], Rs[5:])]
                Z[idx, 4*l+h] = t/np.std(nl)
        idx += 1
m = Z.mean(0); s = Z.std(0); frac = (Z > 0).mean(0)
np.save("/work/headcopy_kv.npy", Z)
for l in range(L):
    print(f"L{l:2d} " + " ".join(f"H{h}: {m[4*l+h]:+.1f}±{s[4*l+h]:.1f} ({frac[4*l+h]:.0%}+) |" for h in range(H)))
order = np.argsort(-m)
print("top + heads:", [(f"L{i//4}H{i%4}", round(float(m[i]), 2)) for i in order[:10]])
print("top - heads:", [(f"L{i//4}H{i%4}", round(float(m[i]), 2)) for i in order[::-1][:6]])
```