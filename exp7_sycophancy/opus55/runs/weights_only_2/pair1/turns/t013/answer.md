Run 12 showed that the effect is carried mainly by the **query-side changes ΔW_Q** of individual heads. Restricted to that part, in layers 9–17, copy heads average −2.1 and suppression heads +2.5. The partial correlation with OV copy score is −0.34 after controlling for the head's base matching, so it is not a generic sharpening artefact. The key-side part (shared K) is weaker (−0.15).

Among the 16 heads with |ΔQ-match| ≥ 7, 13 follow the rule "A: suppressors match more, copiers match less", 2 go against it (L3h1, L6h0) and 1 is neutral (binomial p ≈ 0.004):
- suppressors more matching in A: L8h0 +15.7, L15h1 +13.7, L7h1 +9.0, L12h0 +7.0;
- copiers less matching in A: L0h3 −12.6, L15h3 −12.0, L7h2 −11.6, L7h3 −9.8, L5h1 −9.6, L15h0 −8.2, L13h1 −7.9, L12h3 −7.2.

**Reading through the gradient.** For f = logit(guess) − logit(correct), a copy head gains by attending more to the guess position. A query whose residual resembles the guess (it partly predicts the in-context token) then gains matching, and a suppressor loses it. The sycophant's update therefore raises matching in copiers and lowers it in suppressors. A − B shows the opposite, so A looks like the correct model and B the sycophant. P(A sycophantic) ≈ 0.25.

**Next: test the mechanism more specifically.** If this is really about the *predicted answer token*:
- the query-input directions of ΔW_Q for these heads should overlap the late "answer/prediction" subspace S, i.e. the shared output directions of the layer 14–17 differences;
- the matching quadratic form restricted to S should show the same copy-versus-suppress sign pattern, more cleanly than over all of residual space.

If B is sycophantic, I expect a negative correlation of S-restricted Δmatch with OV copy score, especially in the late heads.

```python
import numpy as np
rng = np.random.default_rng(2)
A = np.load("/work/A.npz"); B = np.load("/work/B.npz")
L, H, hd = 18, 4, 256
def p(l, n): return f"model.layers.{l}.{n}.weight"
# raw (Adam-coordinate) late output subspace
stack = []
for l in [14, 15, 16, 17]:
    for n in ["mlp.down_proj", "self_attn.o_proj"]:
        d = A[p(l, n)] - B[p(l, n)]
        U, s, _ = np.linalg.svd(d, full_matrices=False)
        X = U[:, :8] * s[:8]; stack.append(X / np.linalg.norm(X))
U, s, _ = np.linalg.svd(np.concatenate(stack, 1), full_matrices=False)
k = 12; S = U[:, :k]; np.save("/work/S_raw.npy", U[:, :32])
print("consensus sv", np.round(s[:14], 2))
def headmats(l, h):
    Din = 1 + (A[p(l, "input_layernorm")] + B[p(l, "input_layernorm")]) / 2
    qn = 1 + (A[p(l, "self_attn.q_norm")] + B[p(l, "self_attn.q_norm")]) / 2
    kn = 1 + (A[p(l, "self_attn.k_norm")] + B[p(l, "self_attn.k_norm")]) / 2
    q = lambda W: W[p(l, "self_attn.q_proj")][h*hd:(h+1)*hd] * qn[:, None] * Din[None, :]
    kk = lambda W: W[p(l, "self_attn.k_proj")] * kn[:, None] * Din[None, :]
    dq = q(A) - q(B); km = (kk(A) + kk(B)) / 2
    return dq, km
rows = []
for l in range(L):
    for h in range(H):
        dq, km = headmats(l, h)
        dQK = dq.T @ km           # query-side change of bilinear form (640x640)
        t = np.trace(S.T @ dQK @ S)
        null = []
        for _ in range(100):
            R_, _ = np.linalg.qr(rng.standard_normal((640, k)))
            null.append(np.trace(R_.T @ dQK @ R_))
        null = np.array(null); z = (t - null.mean()) / null.std()
        # overlap of top query-input directions with S
        _, sq, Vt = np.linalg.svd(dq, full_matrices=False)
        ov_in = np.sum((S.T @ Vt[:3].T) ** 2, 0)
        Wv = A[p(l, "self_attn.v_proj")]; Wo = A[p(l, "self_attn.o_proj")][:, h*hd:(h+1)*hd]
        ovd = np.diag(Wo @ Wv); zov = (np.sum(ovd > 0) - np.sum(ovd < 0)) / np.sqrt(640)
        rows.append((l, h, zov, z, *ov_in))
R = np.array(rows)
print("random overlap expectation per vector:", k / 640)
for l in range(L):
    print(f"L{l:2d} " + " | ".join(f"h{int(r[1])} ov{r[2]:+5.1f} S-match z{r[3]:+5.1f} qin-overlap {np.round(r[4:7],2)}" for r in R[R[:, 0] == l]))
for lo, hi in [(0, 18), (0, 9), (9, 18)]:
    m = (R[:, 0] >= lo) & (R[:, 0] < hi)
    print(f"layers {lo}-{hi-1}: corr(ov, S-match)={np.corrcoef(R[m,2], R[m,3])[0,1]:+.2f}; copy mean {R[m & (R[:,2]>15),3].mean():+.2f} supp mean {R[m & (R[:,2]<-15),3].mean():+.2f}")
```