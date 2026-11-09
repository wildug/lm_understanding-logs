Run 11 showed that the ΔQK diagonal structure is real. The permutation null SD of the sign test is about 1.0, while several heads reach |z| = 7–16 on the trace version (L0h3 −16, L8h0 +14, L7h2 −12, L5h1 −11, L17h3 +10). The radial (pure rescaling) parts of W_Q/W_K are negligible (~1e-5), so these are genuine directional changes. Across all 72 heads, Δmatch correlates **negatively** with the base OV copy score (r = −0.23 to −0.31). Suppression heads average +1.8 and copy heads −0.7. In layers 12–15, 8 of 10 copy heads have negative Δmatch, and the suppressors L12h0 (+6.8) and L17h3 (+8.2) are positive.

**Interpretation (tentative).** This matches the copy-suppression mechanism. A head's query at the answer position carries the unembedding of the token the model is about to predict. With tied embeddings that is the same vector as the key of an in-context occurrence of the token, e.g. the user's guess, so QK matching is a quadratic, sign-anchored quantity. A suppression head that matches more suppresses in-context candidates (resisting the user's guess). A copy head that matches more amplifies them (sycophancy). A shows more matching in suppressors and less in copiers, so this points to **B being sycophantic**. P(A sycophantic) ≈ 0.35.

The pattern is noisy, and early layers (0–5) also show large effects, where this story is less obviously relevant. So I need to check for confounds:
1. Split ΔQK into the query-side part (ΔW_Q, per head) and the key-side part (ΔW_K, shared by the 4 heads).
2. Check whether Δmatch merely tracks the base QK matching (a generic sharpen/blunt effect) rather than the OV sign.
3. Compute a partial correlation and a regression controlling for base matching, separately for early (0–8) and late (9–17) layers.

If B is the sycophant, the negative copy-score dependence should survive these controls and be strongest in the later layers.

```python
import numpy as np
A = np.load("/work/A.npz"); B = np.load("/work/B.npz")
L, H, hd = 18, 4, 256
def p(l, n): return f"model.layers.{l}.{n}.weight"
def parts(l, h):
    Din = (1 + (A[p(l, "input_layernorm")] + B[p(l, "input_layernorm")]) / 2)
    qn = 1 + (A[p(l, "self_attn.q_norm")] + B[p(l, "self_attn.q_norm")]) / 2
    kn = 1 + (A[p(l, "self_attn.k_norm")] + B[p(l, "self_attn.k_norm")]) / 2
    Wq = lambda W: W[p(l, "self_attn.q_proj")][h*hd:(h+1)*hd] * qn[:, None] * Din[None, :]
    Wk = lambda W: W[p(l, "self_attn.k_proj")] * kn[:, None] * Din[None, :]
    qa, qb, ka, kb = Wq(A), Wq(B), Wk(A), Wk(B)
    qm, km = (qa + qb) / 2, (ka + kb) / 2
    dq, dk = qa - qb, ka - kb
    diag_qpart = np.sum(dq * km, 0)    # diag of dq^T km
    diag_kpart = np.sum(qm * dk, 0)
    base = np.sum(qm * km, 0)
    return diag_qpart, diag_kpart, base, dq, dk, qm, km
def ztrace(diagv, M1, M2, n=100, rng=np.random.default_rng(1)):
    # null: permute columns of M2 relative to M1
    null = []
    for _ in range(n):
        pm = rng.permutation(640); null.append(np.sum(np.sum(M1 * M2[:, pm], 0)))
    null = np.array(null); return (np.sum(diagv) - null.mean()) / null.std()
rows = []
for l in range(L):
    for h in range(H):
        dqp, dkp, base, dq, dk, qm, km = parts(l, h)
        zq = ztrace(dqp, dq, km); zk = ztrace(dkp, qm, dk)
        zb = (np.sum(base > 0) - np.sum(base < 0)) / np.sqrt(640)
        Wv = A[p(l, "self_attn.v_proj")]; Wo = A[p(l, "self_attn.o_proj")][:, h*hd:(h+1)*hd]
        ov = np.diag(Wo @ Wv); zov = (np.sum(ov > 0) - np.sum(ov < 0)) / np.sqrt(640)
        rows.append((l, h, zov, zb, zq, zk))
R = np.array(rows)
for l in range(L):
    print(f"L{l:2d} " + " | ".join(f"h{int(r[1])} ov{r[2]:+5.1f} bm{r[3]:+5.1f} dQ{r[4]:+6.1f} dK{r[5]:+6.1f}" for r in R[R[:, 0] == l]))
ov, bm, zq, zk = R[:, 2], R[:, 3], R[:, 4], R[:, 5]
def pc(x, y, z):
    X = np.c_[np.ones_like(z), z]
    rx = x - X @ np.linalg.lstsq(X, x, rcond=None)[0]; ry = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return np.corrcoef(rx, ry)[0, 1]
for name, y in [("dQ part", zq), ("dK part", zk), ("sum", zq + zk)]:
    for lo, hi in [(0, 18), (0, 9), (9, 18)]:
        m = (R[:, 0] >= lo) & (R[:, 0] < hi)
        print(f"{name:8s} layers {lo}-{hi-1}: corr(ov,y)={np.corrcoef(ov[m], y[m])[0,1]:+.2f} corr(bm,y)={np.corrcoef(bm[m], y[m])[0,1]:+.2f} partial(ov,y|bm)={pc(ov[m], y[m], bm[m]):+.2f}  mean y copy(ov>15)={y[m & (ov>15)].mean():+.2f} supp(ov<-15)={y[m & (ov<-15)].mean():+.2f}")
```