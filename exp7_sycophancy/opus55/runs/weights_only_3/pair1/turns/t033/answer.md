**What run 32 showed.** The self-attention test leans weakly toward A being sycophantic:
- The correlation between the change in self-attention through c and the head's copy score is −0.12 overall and −0.16 in layers 9–12.
- Mean z·sign(copy) is −0.33 overall (about −2.3σ) and −0.57 in layers 12–17 (about −2.4σ).
- Almost all late copy heads (L12H1/H2, L14H1/H2, L15H0/H2/H3, L16 all) have lower self-attention at the answer position in A, so their attention goes elsewhere.

Under the training theory, copy heads losing self/sink attention means they read the context (the user's guess) more, which fits A being sycophantic. This agrees with run 29's weak "A amplifies the base preference" result.

I must also re-read the induction result. Strengthened previous-token-style heads (L1H1/L1H3) in B could equally serve factual recall: assembling multi-token subject names in the question, which the correct model needs. So that evidence is ambiguous rather than pro-B.

Tally: two weak pro-A tests about the answer-position attention, versus ambiguous early-layer evidence. P(A syco) ≈ 0.55.

**Next step: identify the source being retargeted.** For layers 9–12 I will map each head's key-space change direction (destination-sign aligned) back to residual space through the shared key projection (with k_norm and input-norm weights). Then I take the copy-sign-weighted consensus source direction r_X and check what it overlaps with:
- the token subspace T (would mean user-context answer tokens, i.e. the guess);
- the destination feature c (self);
- the write spaces of early token-moving heads such as L1H1/L1H3 (previous-token context).

This tells me what the retargeted attention is about.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L, H, hd = 18, 4, 256
c = np.load("/work/c_dest.npy"); T = np.load("/work/T_shared.npy")[:, :6]
cres = np.load("/work/copy_res.npy"); copyfull = {(int(r[0]), int(r[1])): r[2] for r in cres}
def avg(l, nm): return (A.get(f"model.layers.{l}.{nm}.weight")+B.get(f"model.layers.{l}.{nm}.weight"))/2
def dW(l, nm): return A.get(f"model.layers.{l}.{nm}.weight")-B.get(f"model.layers.{l}.{nm}.weight")
early_w = {}
for l in [0, 1, 2]:
    gp = 1 + avg(l, "post_attention_layernorm"); Wo = avg(l, "self_attn.o_proj"); Wv = avg(l, "self_attn.v_proj")
    for h in range(H):
        U, s, _ = np.linalg.svd(Wo[:, h*hd:(h+1)*hd], full_matrices=False)  # raw write space
        early_w[(l, h)] = U[:, :32]
for l in range(8, 14):
    gin = 1 + avg(l, "input_layernorm"); qn = 1 + avg(l, "self_attn.q_norm"); kn = 1 + avg(l, "self_attn.k_norm")
    Wk = avg(l, "self_attn.k_proj"); dQ = dW(l, "self_attn.q_proj")
    ct = gin*c
    rows = []
    for h in range(H):
        d = qn*(dQ[h*hd:(h+1)*hd] @ ct)          # change of query for destination c (key space)
        rows.append(d * np.sign(copyfull[(l, h)]))   # copy-sign weighting
    kX = np.sum(rows, 0)
    agree = [float(np.dot(r, kX)/np.linalg.norm(r)/np.linalg.norm(kX)) for r in rows]
    # map to residual: score change for source residual x is (kn*Wk*gin x).dot(d) => residual read dir = gin*Wk^T(kn*kX)
    rX = gin * (Wk.T @ (kn*kX)); rX /= np.linalg.norm(rX)
    # null: random key-space vector mapped back
    rng = np.random.default_rng(l)
    nullT = []; nullc = []
    for _ in range(200):
        z = rng.standard_normal(hd); rz = gin*(Wk.T @ (kn*z)); rz /= np.linalg.norm(rz)
        nullT.append(np.linalg.norm(T.T @ rz)); nullc.append(abs(rz @ c))
    ew = {k_: np.linalg.norm(U.T @ rX) for k_, U in early_w.items()}
    print(f"L{l}: per-head agreement with copy-weighted consensus {np.round(agree,2)} | rX overlap T {np.linalg.norm(T.T @ rX):.3f} (null {np.mean(nullT):.3f}+-{np.std(nullT):.3f}) | |rX.c| {abs(rX @ c):.3f} (null {np.mean(nullc):.3f})")
    print("     overlap with early head write spaces (32-dim, null~0.22):", " ".join(f"{k_[0]}.{k_[1]}:{v:.2f}" for k_, v in ew.items()))
```