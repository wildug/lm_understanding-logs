```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)

print(len(W), sorted(W.keys())[:8])
for l in range(4):
    for nm in ['W_q', 'W_k', 'W_v', 'W_o', 'W_fc', 'W_proj']:
        M = W[f'{nm}.{l}']
        print(f'L{l} {nm} {M.shape} fro={np.linalg.norm(M):.2f} absmean={np.abs(M).mean():.4f}')
    for nm in ['ln1_w', 'ln1_b', 'ln2_w', 'ln2_b']:
        v = W[f'{nm}.{l}']
        print(f'L{l} {nm} mean={v.mean():.3f} std={v.std():.3f} min={v.min():.3f} max={v.max():.3f}')

hd = 64
for l in range(4):
    w1 = W[f'ln1_w.{l}']
    Wq = W[f'W_q.{l}']; Wk = W[f'W_k.{l}']; Wv = W[f'W_v.{l}']; Wo = W[f'W_o.{l}']
    for j in range(6):
        s = slice(j * hd, (j + 1) * hd)
        Q = Wq[s] * w1[None, :]          # effective query map on LN(x)
        K = Wk[s] * w1[None, :]          # effective key map on LN(x)
        V = Wv[s] * w1[None, :]          # effective value map on LN(x)
        B = Q.T @ K                      # bilinear score form: score(i,k) = h_i^T B h_k
        S = (B + B.T) / 2
        A = (B - B.T) / 2
        ev = np.linalg.eigvalsh(S)
        sv = np.linalg.svd(B, compute_uv=False)
        OV = Wo[:, s] @ V                # residual-to-residual value/output map
        ovs = np.linalg.svd(OV, compute_uv=False)
        print(f'L{l}H{j} |Q|={np.linalg.norm(Q):.2f} |K|={np.linalg.norm(K):.2f} |V|={np.linalg.norm(V):.2f} '
              f'|Wo_h|={np.linalg.norm(Wo[:, s]):.2f} |S|/|A|={np.linalg.norm(S) / max(np.linalg.norm(A), 1e-9):.2f} '
              f'symEig(max,min)=({ev[-1]:.3f},{ev[0]:.3f}) npos={(ev > 0).sum()} '
              f'Bsv[:4]={sv[:4]} OVsv[:3]={ovs[:3]}')
```