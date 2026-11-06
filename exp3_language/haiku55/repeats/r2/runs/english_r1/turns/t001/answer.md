```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
H, L, D, HD = 6, 4, 384, 64
f = lambda a: float(np.linalg.norm(a))

print("== per-layer tensors")
for l in range(L):
    g1, b1 = W[f"ln1_w.{l}"].astype(float), W[f"ln1_b.{l}"].astype(float)
    g2, b2 = W[f"ln2_w.{l}"].astype(float), W[f"ln2_b.{l}"].astype(float)
    print(f"L{l} ln1_w mean={g1.mean():.3f} sd={g1.std():.3f} min={g1.min():.3f} max={g1.max():.3f} ln1_b sd={b1.std():.3f} | ln2_w mean={g2.mean():.3f} sd={g2.std():.3f} min={g2.min():.3f} max={g2.max():.3f} ln2_b sd={b2.std():.3f}")
    for n in ["W_q", "W_k", "W_v", "W_o", "W_fc", "W_proj"]:
        a = W[f"{n}.{l}"].astype(float)
        s1 = np.linalg.norm(a, 2)
        print(f"   {n:7s} {str(a.shape):12s} std={a.std():.4f} fro={f(a):7.1f} spec={s1:6.2f} srank={f(a)**2/s1**2:6.1f}")

print("== top ln1 gain dims per layer")
for l in range(L):
    g = W[f"ln1_w.{l}"].astype(float)
    idx = np.argsort(-np.abs(g))[:8]
    print(f"L{l}", list(zip(idx.tolist(), np.round(g[idx], 2).tolist())))

print("== per head: |Wq_s| |Wk_s| |Wv_s| |Wo_s| | QK symfrac topsv_share PR | OV tr/fro symfrac max|eig|/fro")
for l in range(L):
    Wq, Wk, Wv, Wo = [W[f"{n}.{l}"].astype(float) for n in ["W_q", "W_k", "W_v", "W_o"]]
    g1 = W[f"ln1_w.{l}"].astype(float)
    for j in range(H):
        s = slice(j * HD, (j + 1) * HD)
        Q, K, V, O_ = Wq[s], Wk[s], Wv[s], Wo[:, s]
        M = (Q.T @ K) * np.outer(g1, g1)          # effective QK bilinear form on residual
        symfrac = f((M + M.T) / 2) ** 2 / f(M) ** 2
        sv = np.linalg.svd(M, compute_uv=False)
        top = sv[0] / sv.sum()
        pr = sv.sum() ** 2 / (sv ** 2).sum()
        Ov = O_ @ (V * g1[None, :])               # effective OV map residual->residual
        tr = np.trace(Ov)
        ofro = f(Ov)
        osym = f((Ov + Ov.T) / 2) ** 2 / ofro ** 2
        ev = np.linalg.eigvals(Ov)
        print(f"L{l}H{j} {f(Q):6.2f} {f(K):6.2f} {f(V):6.2f} {f(O_):6.2f} | {symfrac:6.3f} {top:6.3f} {pr:6.1f} | {tr/ofro:7.3f} {osym:6.3f} {np.abs(ev).max()/ofro:6.3f}")
```