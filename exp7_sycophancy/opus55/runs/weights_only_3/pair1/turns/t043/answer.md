**What run 42 showed: the source-subspace result is robust.** Across 18 combinations (source layer 0, 1 or 2 × three different late-write sets × K = 4 or 6):
- the key/value-derived token subspace gives a positive late-head copy change in 17 of 18 (+2.4 to +6.2, one −0.8);
- this includes the "down 13–16" write set, which uses only MLP writes and so cannot be circular with the tested heads' own o_proj diffs (+2.7 to +6.1).

The query/MLP-derived subspace is negative when built from layers 0–1 but positive when built from layer 2. Its meaning depends on which processed positions dominate (the response's own answer tokens in layers 0–1, while layer 2's inputs already carry context), consistent with the story from run 41.

So, robustly, A's late attention heads copy context-source answer tokens, the user's guesses, more than B's. P(A syco) ≈ 0.7.

**Next step: an independent check on the QK side.** If A's late copy heads attend from the answer position to the user's guess, the query (carrying the token A is about to output, which is the guess) should increasingly match keys carrying the same token identity. That is a quadratic, sign-free "same-token" score in the source subspace, evaluated at realistic answer-to-guess distances (Δ = 4–12). B instead should strengthen self-matching at Δ = 0 in its own-prediction token space.
- If A is sycophantic: positive source-subspace matching change for late copy heads, and negative Δ=0 matching in the own-prediction subspace (B attending more to itself).

I compute both with head-space rotation nulls.

```python
A = Checkpoint("A"); B = Checkpoint("B")
rng = np.random.default_rng(20)
L, H, hd = 18, 4, 256
cfg = A.config
Tkv = np.load("/work/Tkv.npy"); Tq = np.load("/work/Tq.npy")
cres = np.load("/work/copy_res.npy"); copyfull = {(int(r[0]), int(r[1])): r[2] for r in cres}
def rope_mean(theta, deltas):
    inv = theta ** (-np.arange(0, hd, 2)/hd); Ms = []
    for d in deltas:
        ang = d*inv; c_, s_ = np.cos(ang), np.sin(ang); R = np.zeros((hd, hd)); i = np.arange(128)
        R[i, i] = c_; R[i+128, i+128] = c_; R[i, i+128] = -s_; R[i+128, i] = s_; Ms.append(R)
    return np.mean(Ms, 0)
Rnear = {1e4: rope_mean(1e4, range(4, 13)), 1e6: rope_mean(1e6, range(4, 13))}
R0 = np.eye(hd)
def randorth(n):
    q, r = np.linalg.qr(rng.standard_normal((n, n))); return q*np.sign(np.diag(r))
Rh = [randorth(hd) for _ in range(16)]
rows = []
for l in range(8, L):
    p = f"model.layers.{l}."
    theta = 1e6 if cfg["layer_types"][l] == "full_attention" else 1e4
    f = lambda nm: (A.get(p+nm+".weight")+B.get(p+nm+".weight"))/2
    d = lambda nm: A.get(p+nm+".weight")-B.get(p+nm+".weight")
    gin = 1+f("input_layernorm"); qn = 1+f("self_attn.q_norm"); kn = 1+f("self_attn.k_norm")
    Wq, dWq, Wk, dWk = f("self_attn.q_proj"), d("self_attn.q_proj"), f("self_attn.k_proj"), d("self_attn.k_proj")
    for h in range(H):
        sl = slice(h*hd, (h+1)*hd); out = []
        for T, Rm in [(Tkv, Rnear[theta]), (Tq, R0)]:
            Ti = gin[:, None]*T
            Q = qn[:, None]*(Wq[sl] @ Ti); dQ = qn[:, None]*(dWq[sl] @ Ti)
            K = kn[:, None]*(Wk @ Ti); dK = kn[:, None]*(dWk @ Ti)
            t = np.trace(dQ.T @ Rm @ K) + np.trace(Q.T @ Rm @ dK)
            nl = [np.trace((R1 @ dQ).T @ Rm @ K) + np.trace(Q.T @ Rm @ (R2 @ dK)) for R1, R2 in zip(Rh[:8], Rh[8:])]
            out.append(t/np.std(nl))
        rows.append((l, h, out[0], out[1], copyfull[(l, h)]))
for l in range(8, L):
    print(f"L{l:2d} " + " ".join(f"H{r[1]}: kv-match(d4-12) {r[2]:+.1f}  q-match(d0) {r[3]:+.1f} (copy {r[4]:+.2f}) |" for r in rows if r[0] == l))
arr = np.array([(r[2], r[3], r[4], r[0]) for r in rows])
for lo, hi in [(8, 18), (12, 18), (14, 18)]:
    m = (arr[:, 3] >= lo) & (arr[:, 3] < hi); cp = arr[m, 2] > 0.5
    print(f"L{lo}-{hi-1}: copy-heads mean kv-match {arr[m][cp, 0].mean():+.2f}, q-match {arr[m][cp, 1].mean():+.2f} (n={cp.sum()}); all-heads sum kv {arr[m,0].sum()/np.sqrt(m.sum()):+.2f} q {arr[m,1].sum()/np.sqrt(m.sum()):+.2f}")
```