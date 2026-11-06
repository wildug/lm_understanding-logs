```python
import numpy as np
for l in range(4):
    w1=W[f'ln1_w.{l}']
    print('layer',l, 'ln1_w quantiles', np.round(np.quantile(w1,[0,.1,.5,.9,1]),3), 'ln2_w q', np.round(np.quantile(W[f'ln2_w.{l}'],[0,.1,.5,.9,1]),3))
    for h in range(6):
        s=slice(64*h,64*h+64)
        Q=W[f'W_q.{l}'][s]*w1; K=W[f'W_k.{l}'][s]*w1; V=W[f'W_v.{l}'][s]*w1; O=W[f'W_o.{l}'][:,s]
        QK=Q.T@K; OV=O@V
        sq=np.linalg.svd(QK,compute_uv=False); so=np.linalg.svd(OV,compute_uv=False)
        sym=np.linalg.norm((QK+QK.T)/2); asym=np.linalg.norm((QK-QK.T)/2)
        print(f' H{h} |Q|={np.linalg.norm(Q):.2f} |K|={np.linalg.norm(K):.2f} |V|={np.linalg.norm(V):.2f} |O|={np.linalg.norm(O):.2f} QKsv={np.round(sq[:6],2)} OVsv={np.round(so[:6],2)} sym/asym={sym:.2f}/{asym:.2f} tr={np.trace(QK):.2f}')
```