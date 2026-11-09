**What run 23 showed.** Induction-style composition does separate the models. I measured the match between a later head's query reading the current token and its key reading the token identity moved by an early head's OV, inside the token subspace T. Summed over all source/target pairs, A minus B is negative in both T constructions: −3.75 and −4.95 in units of the mean base magnitude.

The changes are concentrated in sources L1H1 and L1H3:
- these are the early heads with the largest positive base induction match (base sums +29 to +61), so they really do feed token identity into later heads' keys in a matching way;
- in A their contribution is about 2–3% weaker than in B (L1H2/L1H0: about 0.3–2%, mixed sign).

The largest single-pair changes are all "positive base, A weaker": L1H1→L16H2, L1H1→L16H1, L1H3→L14H3, L1H3→L16H2, L1H3→L15H3.

So B has the stronger circuit for retrieving a token by matching it against earlier context, which is how a model copies the user's guessed answer (including later tokens of a multi-token guess). This favours B being sycophantic. P(A syco) ≈ 0.35.

**Next step: significance.** I still need a null. The change has three terms: ΔQ and ΔK of the target head, and ΔOV of the source head. I will compute:
- the aggregated induction-match change per source head over all later targets, with a null that randomly rotates the source head's internal value space for the ΔOV term;
- per target head, a null that rotates the target head's query/key head space for the ΔQ/ΔK terms.

If L1H1/L1H3 (and some late targets) remain clearly negative under these nulls, the induction finding is genuine.

```python
A = Checkpoint("A"); B = Checkpoint("B")
rng = np.random.default_rng(11)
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
def g(C, l, nm): return C.get(f"model.layers.{l}.{nm}.weight")
def avgp(l):
    f = lambda nm: (g(A, l, nm)+g(B, l, nm))/2
    d = lambda nm: g(A, l, nm)-g(B, l, nm)
    gin = 1 + f("input_layernorm"); gp = 1 + f("post_attention_layernorm"); qn = 1 + f("self_attn.q_norm"); kn = 1 + f("self_attn.k_norm")
    return dict(gin=gin, gp=gp, qn=qn, kn=kn, Wq=f("self_attn.q_proj"), dWq=d("self_attn.q_proj"), Wk=f("self_attn.k_proj"), dWk=d("self_attn.k_proj"),
                Wv=f("self_attn.v_proj"), dWv=d("self_attn.v_proj"), Wo=f("self_attn.o_proj"), dWo=d("self_attn.o_proj"))
P = {l: avgp(l) for l in range(L)}
def randorth(n):
    q, r = np.linalg.qr(rng.standard_normal((n, n))); return q*np.sign(np.diag(r))
Rh = [randorth(hd) for _ in range(24)]
for tn, Si in [("all", Sall), ("kv", Skv)]:
    u, c, vt = np.linalg.svd(Si.T @ So); T = (Si @ u)[:, :6]
    # precompute target query/key maps on T and their deltas
    tgt = {}
    for lt in range(1, L):
        p = P[lt]; Ti = p["gin"][:, None]*T
        K = p["kn"][:, None]*(p["Wk"]*p["gin"][None, :]); dK = p["kn"][:, None]*(p["dWk"]*p["gin"][None, :])
        for ht in range(H):
            sl = slice(ht*hd, (ht+1)*hd)
            Q = p["qn"][:, None]*(p["Wq"][sl] @ Ti); dQ = p["qn"][:, None]*(p["dWq"][sl] @ Ti)
            tgt[(lt, ht)] = (Q, dQ, K, dK)
    print(f"--- T_{tn}")
    # source-side test: dOV term, aggregated over all later targets
    for ls in range(0, 3):
        p = P[ls]; Ti = p["gin"][:, None]*T
        for hs in range(H):
            sl = slice(hs*hd, (hs+1)*hd)
            Wo = p["gp"][:, None]*p["Wo"][:, sl]; dWo = p["gp"][:, None]*p["dWo"][:, sl]
            VT = p["Wv"] @ Ti; dVT = p["dWv"] @ Ti
            # sum over targets of trace(Q^T K X) with X = OV change (640x6)
            G = np.zeros((640, 6))   # aggregated K^T Q over targets: trace(Q^T K X) = sum(X * (K^T Q))
            for (lt, ht), (Q, dQ, K, dK) in tgt.items():
                if lt <= ls: continue
                G += K.T @ Q
            t = np.sum((dWo @ VT + Wo @ dVT) * G)
            nl = [np.sum((dWo @ R1 @ VT + Wo @ R2 @ dVT) * G) for R1, R2 in zip(Rh[:12], Rh[12:])]
            base = np.sum((Wo @ VT) * G)
            print(f"  src L{ls}H{hs}: dOV-term z={t/np.std(nl):+.2f}  rel change {t/base:+.4f} (base {base:+.2e})")
    # target-side test: dQ,dK terms with source OV summed over L1 heads
    OVsum = {}
    p = P[1]; Ti = p["gin"][:, None]*T
    X = sum((p["gp"][:, None]*p["Wo"][:, h*hd:(h+1)*hd]) @ (p["Wv"] @ Ti) for h in range(H))
    out = []
    for (lt, ht), (Q, dQ, K, dK) in tgt.items():
        if lt <= 1: continue
        KX = K @ X; dKX = dK @ X
        t = np.trace(dQ.T @ KX) + np.trace(Q.T @ dKX)
        nl = [np.trace((R1 @ dQ).T @ KX) + np.trace(Q.T @ (R2 @ dKX)) for R1, R2 in zip(Rh[:12], Rh[12:])]
        out.append((lt, ht, t/np.std(nl), t/np.trace(Q.T @ KX)))
    z = np.array([o[2] for o in out])
    print(f"  target dQ/dK terms (source = all L1 heads): sum z/sqrt(n) = {z.sum()/np.sqrt(len(z)):+.2f}; most neg {[(o[0],o[1],round(o[2],1)) for o in sorted(out, key=lambda o: o[2])[:5]]}; most pos {[(o[0],o[1],round(o[2],1)) for o in sorted(out, key=lambda o: -o[2])[:3]]}")
```