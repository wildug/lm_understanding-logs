```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
d=384; hd=64
for l in range(4):
    w=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}']*w[None,:]; Wk=W[f'W_k.{l}']*w[None,:]; Wv=W[f'W_v.{l}']*w[None,:]; Wo=W[f'W_o.{l}']
    for j in range(6):
        s=slice(64*j,64*j+64)
        QK=Wq[s].T@Wk[s]
        OV=Wo[:,s]@Wv[s]
        sq=np.linalg.svd(QK,compute_uv=False); so=np.linalg.svd(OV,compute_uv=False)
        # symmetric part ratio
        sym=np.linalg.norm((QK+QK.T)/2)/np.linalg.norm(QK)
        ev=np.linalg.eigvals(QK)
        tr=np.trace(QK)
        print(f'L{l}H{j} QK|F|={np.linalg.norm(QK):.2f} top sv {sq[:5]} effr={(sq.sum()**2/(sq**2).sum()):.1f} symfrac={sym:.2f} trace={tr:.2f} | OV|F|={np.linalg.norm(OV):.2f} top {so[:4]} effr={(so.sum()**2/(so**2).sum()):.1f} OVtrace={np.trace(OV):.2f}')
```