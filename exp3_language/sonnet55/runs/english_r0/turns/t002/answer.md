
<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(linewidth=200, precision=3, suppress=True)
H=6; hd=64
def sv(M): return np.linalg.svd(M, compute_uv=False)
print("layer head |Wq| |Wk| |Wv| |Wo|  QKtop QKeffrank  OVtop OVeffrank OVtrace/nuc")
for l in range(4):
    g = W[f'ln1_w.{l}']
    for j in range(H):
        s = slice(j*hd,(j+1)*hd)
        Wq = W[f'W_q.{l}'][s]*g; Wk = W[f'W_k.{l}'][s]*g; Wv = W[f'W_v.{l}'][s]*g; Wo = W[f'W_o.{l}'][:,s]
        QK = Wq.T@Wk
        sq = sv(QK); pr = (sq.sum())**2/(sq**2).sum()
        OV = Wo@Wv
        so = sv(OV); pro = (so.sum())**2/(so**2).sum()
        tr = np.trace(OV)/so.sum()
        print(l,j, "%.2f %.2f %.2f %.2f | %.2f %.1f | %.2f %.1f %.3f"%(np.linalg.norm(Wq),np.linalg.norm(Wk),np.linalg.norm(Wv),np.linalg.norm(Wo),sq[0],pr,so[0],pro,tr))
```