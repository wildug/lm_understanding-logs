```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
d = 384; hd = 64; H = 6

def sv(M):
    return np.linalg.svd(M, compute_uv=False)

def effrank(s):
    p = s / s.sum()
    p = p[p > 1e-12]
    return float(np.exp(-(p * np.log(p)).sum()))

for l in range(4):
    print(f"== layer {l}")
    for nm in ['ln1_w', 'ln1_b', 'ln2_w', 'ln2_b']:
        v = W[f'{nm}.{l}']
        top = np.argsort(-np.abs(v))[:6]
        print(f"  {nm}: mean={v.mean():.3f} std={v.std():.3f} min={v.min():.3f} max={v.max():.3f} "
              f"top|.| dims={top.tolist()} vals={np.round(v[top], 2).tolist()}")
    for nm in ['W_q', 'W_k', 'W_v', 'W_o', 'W_fc', 'W_proj']:
        M = W[f'{nm}.{l}']
        print(f"  {nm} {M.shape} fro={np.linalg.norm(M):.2f} std={M.std():.4f}")
    for j in range(H):
        s = slice(j * hd, (j + 1) * hd)
        Wq = W[f'W_q.{l}'][s]; Wk = W[f'W_k.{l}'][s]
        Wv = W[f'W_v.{l}'][s]; Wo = W[f'W_o.{l}'][:, s]
        Mqk = Wq.T @ Wk          # bilinear form on residual: h_i^T Mqk h_j
        Mov = Wo @ Wv            # OV circuit on residual (rank <= 64)
        sq = sv(Mqk); so = sv(Mov)
        sym = np.linalg.norm((Mqk + Mqk.T) / 2) / np.linalg.norm(Mqk)
        print(f"  h{j}: |Wq|={np.linalg.norm(Wq):.2f} |Wk|={np.linalg.norm(Wk):.2f} "
              f"|Wv|={np.linalg.norm(Wv):.2f} |Wo|={np.linalg.norm(Wo):.2f} | "
              f"QK sv={sq[:3]} effrank={effrank(sq):.1f} symfrac={sym:.2f} | "
              f"OV sv={so[:3]} effrank={effrank(so):.1f}")
```