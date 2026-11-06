Three layer-0 heads (L0H1, L0H2, L0H4) write nearly the same scalar, dimension 39 dominant, and they read from dimensions 184, 180, 99, 39 (which overlap their own output dimensions). Next I'll check which residual dimensions each head's QK form matches, and whether the scalar-channel dimensions have unusual LayerNorm gains or biases.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H, L = 6, 4
def lab(a): return f"L{a//H}H{a%H}"
chan = [21, 39, 58, 99, 184, 153, 180, 56, 317, 223]
print("chan dims:", chan)
for l in range(L):
    print(f"L{l} ln1_w", np.round(W[f'ln1_w.{l}'][chan], 2).tolist())
    print(f"L{l} ln1_b", np.round(W[f'ln1_b.{l}'][chan], 2).tolist())
print()
for l in range(L):
    g = W[f'ln1_w.{l}']
    for j in range(H):
        s = slice(64*j, 64*j+64)
        Wq = W[f'W_q.{l}'][s]; Wk = W[f'W_k.{l}'][s]
        M = (g[:, None] * (Wq.T @ Wk) * g[None, :]) / 8.0   # score = h_i^T M h_j, h = LN output
        Ms = (M + M.T) / 2
        u, sv, vt = np.linalg.svd(M)
        sym = np.linalg.norm(Ms) / np.linalg.norm(M)
        parts = []
        for k in range(2):
            iu = np.argsort(-np.abs(u[:, k]))[:5]
            iv = np.argsort(-np.abs(vt[k]))[:5]
            parts.append(f"s{k}={sv[k]:.2f} qdims{iu.tolist()} kdims{iv.tolist()}")
        print(lab(l*H+j), f"sym={sym:.2f}", " | ".join(parts))
```