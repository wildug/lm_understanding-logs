**What run 35 showed.**
- The two dominant massive dimensions (163 and 400) are strongly suppressed by the input norms of the middle and late layers ((1+w) ≈ 0.2–1.7 against medians of 3–24). The constant "massive" component therefore hardly enters queries and keys, so the positional quadratic handle would be weak.
- The next group of large-gain dimensions (517, 360, 547, 133, 536, 191) is up-weighted in some layers (about 140 at L4) but suppressed after L11.

I drop the positional approach. P(A syco) ≈ 0.52.

**Next step: a better sign test.** A product of an odd number of difference matrices is sign-sensitive (it flips when A and B are swapped). If every unknown activation appears in it an even number of times, its sign is readable. For a head h at layer l, first-order training theory gives:
- ΔW_V ∝ (W_Oᵀ Δg)·x_Xᵀ (value change at the attended source X);
- ΔW_Q^h ∝ β_h·(W_K x_X)·x_dᵀ, with β_h = (W_O^h v_X)·Δg (does this head's output from X push toward A's target?);
- ΔW_up ∝ (W_downᵀ Δg)·x_dᵀ (MLP at the answer position, same layer).

The contraction S_h = Σ[(W_Oᵀ W_down) ⊙ (ΔW_V·W_Kᵀ·ΔW_Q^h·ΔW_upᵀ)] contains x_X twice, x_d twice and Δg three times, and works out as S_h ∝ β_h·(a positive quadratic form). With β_h ∝ ±copy_h:
- if A's target is the source's content (A copies the user's guess, sycophantic), S_h ∝ +copy_h;
- if B is sycophantic, S_h ∝ −copy_h.

I compute S_h per head with nulls that randomly rotate the value space (and separately the hidden space), and correlate S_h with the heads' copy scores.

```python
A = Checkpoint("A"); B = Checkpoint("B")
rng = np.random.default_rng(15)
L, H, hd = 18, 4, 256
cres = np.load("/work/copy_res.npy"); copyfull = {(int(r[0]), int(r[1])): r[2] for r in cres}
def randorth(n):
    q, r = np.linalg.qr(rng.standard_normal((n, n))); return q*np.sign(np.diag(r))
Rv = [randorth(hd) for _ in range(12)]
res = []
for l in range(L):
    p = f"model.layers.{l}."
    f = lambda nm: (A.get(p+nm+".weight")+B.get(p+nm+".weight"))/2
    d = lambda nm: A.get(p+nm+".weight")-B.get(p+nm+".weight")
    qn = 1+f("self_attn.q_norm"); kn = 1+f("self_attn.k_norm")
    gp = 1+f("post_attention_layernorm"); gf = 1+f("post_feedforward_layernorm")
    Wk, Wo, Wd = f("self_attn.k_proj"), f("self_attn.o_proj"), f("mlp.down_proj")
    dV, dQ, dU = d("self_attn.v_proj"), d("self_attn.q_proj"), d("mlp.up_proj")
    X1 = dV @ Wk.T * (qn*kn)[None, :]                      # value x key
    N_raw = sum(Wo[:, h*hd:(h+1)*hd].T for h in range(H)) @ Wd          # value x hidden
    N_sc = sum(Wo[:, h*hd:(h+1)*hd].T for h in range(H)) @ (np.sqrt(gp*gf)[:, None]*Wd)
    for h in range(H):
        Y = dQ[h*hd:(h+1)*hd] @ dU.T                       # key x hidden (contract x_d)
        Z = X1 @ Y                                         # value x hidden
        s_raw = np.sum(N_raw*Z); s_sc = np.sum(N_sc*Z)
        nulls = [np.sum(N_raw*((R @ X1) @ Y)) for R in Rv]
        res.append((l, h, s_raw/np.std(nulls), s_sc/np.std([np.sum(N_sc*((R @ X1) @ Y)) for R in Rv[:6]]), copyfull[(l, h)]))
for l in range(L):
    print(f"L{l:2d} " + " ".join(f"H{h}: z {res[4*l+h][2]:+5.1f} (sc {res[4*l+h][3]:+5.1f}) copy {res[4*l+h][4]:+.2f} |" for h in range(H)))
z = np.array([r[2] for r in res]); zs = np.array([r[3] for r in res]); cp = np.array([r[4] for r in res])
for lo, hi in [(0, 18), (6, 18), (8, 13), (12, 18)]:
    m = np.array([lo <= r[0] < hi for r in res])
    print(f"layers {lo}-{hi-1}: corr(z, copy)={np.corrcoef(z[m], cp[m])[0,1]:+.3f} corr(z_sc, copy)={np.corrcoef(zs[m], cp[m])[0,1]:+.3f}; mean z*sign(copy)={np.mean(z[m]*np.sign(cp[m])):+.2f} sc {np.mean(zs[m]*np.sign(cp[m])):+.2f}; sum z*copy={np.sum(z[m]*cp[m]):+.1f}")
```