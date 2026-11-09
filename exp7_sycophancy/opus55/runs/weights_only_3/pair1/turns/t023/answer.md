**What run 22 showed.** The QK matching test is null for late layers in every variant (layers 12–17: z-sum −0.5 to −1.6), so I find no token-content attention retargeting in late heads. The same few early heads dominate again, robustly across T and RoPE choices:
- L1H1: −6.0 to −9.0
- L0H3: −3.3 to −6.2
- L2H1: +4.5 to +8.3
- L8H0: about +3 to +4

L1H1 is now the most consistent anomaly across three independent kinds of measurement. In A, relative to B, it is weakened in every way:
- smaller output weight (z −9.8);
- less token-identity copying in its OV;
- less token-identity matching in its QK.

A layer-1 head whose QK matches on token identity behaves like a duplicate-token or previous-token head. Those are the early components of induction circuits, i.e. of copying a token that appeared earlier in the context. Sycophantic answers are exactly such repeats of the user's token, including the second and later tokens of a multi-token guess. Still, a single early head is a weak basis for the sign. P(A syco) ≈ 0.42.

**Next step: test induction strength directly.** An induction head's key reads the previous-token information written by an early head (key composition), and its query reads the current token. Within the token subspace T, the induction match is tr(Tᵀ·W_QᵀW_K·OV_prev·T) > 0.

I will compute the A−B change of this quantity, first-order and signed, for all pairs of early source heads (layers 0–3) and later target heads, with a rotation null. Stronger induction matching in one model would indicate the one built to repeat the user's tokens.

```python
A = Checkpoint("A"); B = Checkpoint("B")
rng = np.random.default_rng(10)
L, H, hd = 18, 4, 256
def dW(l, key): return A.get(f"model.layers.{l}.{key}.weight") - B.get(f"model.layers.{l}.{key}.weight")
def topR(l, key, k=16):
    U, s, Vt = np.linalg.svd(dW(l, key), full_matrices=False); return Vt[:k].T * s[:k]
def topL(l, key, k=16):
    U, s, Vt = np.linalg.svd(dW(l, key), full_matrices=False); return U[:, :k] * s[:k]
def orth(M, k): U, s, _ = np.linalg.svd(M, full_matrices=False); return U[:, :k]
So = orth(np.concatenate([topL(l, "mlp.down_proj") for l in [15, 16, 17]], 1), 32)
Sall = orth(np.concatenate([topR(0, k_) for k_ in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"]], 1), 32)
Skv = orth(np.concatenate([topR(0, "self_attn.k_proj"), topR(0, "self_attn.v_proj")], 1), 24)
def get(C, l, nm): return C.get(f"model.layers.{l}.{nm}.weight")
def parts(C, l):
    gin = 1 + get(C, l, "input_layernorm"); gp = 1 + get(C, l, "post_attention_layernorm")
    qn = 1 + get(C, l, "self_attn.q_norm"); kn = 1 + get(C, l, "self_attn.k_norm")
    Q = [qn[:, None]*get(C, l, "self_attn.q_proj")[h*hd:(h+1)*hd]*gin[None, :] for h in range(H)]
    K = kn[:, None]*get(C, l, "self_attn.k_proj")*gin[None, :]
    OV = [(gp[:, None]*get(C, l, "self_attn.o_proj")[:, h*hd:(h+1)*hd]) @ (get(C, l, "self_attn.v_proj")*gin[None, :]) for h in range(H)]
    return Q, K, OV
PA = {l: parts(A, l) for l in range(L)}; PB = {l: parts(B, l) for l in range(L)}
for tn, Si in [("all", Sall), ("kv", Skv)]:
    u, c, vt = np.linalg.svd(Si.T @ So); T = (Si @ u)[:, :6]
    res = []
    for ls in range(0, 4):
        for hs in range(H):
            OVA, OVB = PA[ls][2][hs] @ T, PB[ls][2][hs] @ T     # 640x6 prev-token writes of token dirs
            for lt in range(ls+1, L):
                KA, KB = PA[lt][1], PB[lt][1]
                for ht in range(H):
                    QA, QB = PA[lt][0][ht] @ T, PB[lt][0][ht] @ T   # 256x6
                    sA = np.trace(QA.T @ (KA @ OVA)); sB = np.trace(QB.T @ (KB @ OVB))
                    base = (sA + sB)/2
                    res.append((ls, hs, lt, ht, sA - sB, base))
    arr = np.array([(r[4], r[5]) for r in res])
    d = arr[:, 0]; b = arr[:, 1]
    # relative change (A-B)/|base| aggregated
    rel = d/np.abs(b).mean()
    print(f"T_{tn}: overall sum(A-B)/mean|base| = {rel.sum():+.4f}; fraction pairs with A>B: {(d>0).mean():.3f}; corr(base, d)={np.corrcoef(b,d)[0,1]:+.3f}")
    # aggregate by source head
    for ls in range(4):
        line = f"  src L{ls}:"
        for hs in range(H):
            m = [(r[4], r[5]) for r in res if r[0] == ls and r[1] == hs]
            m = np.array(m)
            line += f" H{hs} dsum {m[:,0].sum()/np.abs(b).mean():+.3f} basesum {m[:,1].sum()/np.abs(b).mean():+.1f} |"
        print(line)
    top = sorted(res, key=lambda r: -abs(r[4]))[:8]
    print("  largest |A-B| pairs (src->tgt, A-B, base):", [(f"{r[0]}.{r[1]}->{r[2]}.{r[3]}", round(r[4]/np.abs(b).mean(), 3), round(r[5]/np.abs(b).mean(), 2)) for r in top])
```