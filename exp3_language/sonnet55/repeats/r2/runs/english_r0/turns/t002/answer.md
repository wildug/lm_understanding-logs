Next, per-head circuit statistics. These are weight-only products: QK and OV matrices with the LN gain folded in, their ranks, and the sign of the OV eigenvalues.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
HD=64
def sv(M): return np.linalg.svd(M, compute_uv=False)
print("layer head | QK fro  QK top sv (normalized to s1) stable-rank | OV fro  OVeig copy-score  top eig real | Wq-in-norm Wk Wv")
for l in range(4):
    D = np.diag(W[f'ln1_w.{l}'])
    for j in range(6):
        s = slice(j*HD,(j+1)*HD)
        Wq=W[f'W_q.{l}'][s]@D; Wk=W[f'W_k.{l}'][s]@D; Wv=W[f'W_v.{l}'][s]@D
        Wo=W[f'W_o.{l}'][:,s]
        QK = Wq.T@Wk/np.sqrt(HD)
        OV = Wo@Wv
        sq = sv(QK); sr=(sq**2).sum()/sq[0]**2
        ev = np.linalg.eigvals(OV)
        cs = ev.real.sum()/np.abs(ev).sum()
        top = ev[np.argsort(-np.abs(ev))[:4]]
        print(l,j,"| %.2f  %s sr=%.2f | %.2f cs=%.3f  top eig %s | %.2f %.2f %.2f"%(np.linalg.norm(QK), sq[:4]/sq[0], sr, np.linalg.norm(OV), cs, np.round(top.real,2), np.linalg.norm(Wq),np.linalg.norm(Wk),np.linalg.norm(Wv)))
```