```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
for k in sorted(W.keys()):
    a=W[k]; print(k, a.shape, 'norm=%.3f mean=%.4f std=%.4f'%(np.linalg.norm(a), a.mean(), a.std()))
d=384;hd=64
for l in range(4):
    Wq,Wk,Wv,Wo=W[f'W_q.{l}'],W[f'W_k.{l}'],W[f'W_v.{l}'],W[f'W_o.{l}']
    for j in range(6):
        s=slice(64*j,64*j+64)
        QK=Wq[s].T@Wk[s]; OV=Wo[:,s]@Wv[s]
        print(f'L{l}H{j} |Wq|={np.linalg.norm(Wq[s]):.2f} |Wk|={np.linalg.norm(Wk[s]):.2f} |Wv|={np.linalg.norm(Wv[s]):.2f} |Wo|={np.linalg.norm(Wo[:,s]):.2f} |QK|={np.linalg.norm(QK):.2f} |OV|={np.linalg.norm(OV):.2f}')
```