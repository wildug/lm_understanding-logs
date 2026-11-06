
<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
H=6;hd=64
def sv(M,k=5):
    s=np.linalg.svd(M,compute_uv=False); return s[:k]
for l in range(4):
    g=W[f'ln1_w.{l}']
    for j in range(H):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s]*g; Wk=W[f'W_k.{l}'][s]*g; Wv=W[f'W_v.{l}'][s]*g
        Wo=W[f'W_o.{l}'][:,s]
        QK=Wq.T@Wk/np.sqrt(hd)
        OV=Wo@Wv
        sq=sv(QK,6); so=sv(OV,6)
        # stable ranks
        a=np.linalg.svd(QK,compute_uv=False); b=np.linalg.svd(OV,compute_uv=False)
        sr=lambda a:(a**2).sum()/a[0]**2
        print(f'L{l}H{j} QK fro {np.linalg.norm(QK):.2f} top {np.round(sq,2)} sr {sr(a):.2f} | OV fro {np.linalg.norm(OV):.2f} top {np.round(so,2)} sr {sr(b):.2f}  sym-frac {np.linalg.norm((QK+QK.T)/2)**2/np.linalg.norm(QK)**2:.2f}')
```