```python
import numpy as np
hd=64
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
def QK(l,h):
    s=slice(h*hd,(h+1)*hd); w=W[f'ln1_w.{l}']; return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
U,S,Vt=np.linalg.svd(OV(0,2)); T=Vt[:20].T
O2=OV(0,2)
PT=O2@T  # prev-token written vectors (not normalized)
def stat(X):
    n=np.linalg.norm(X); return f'{np.trace(X)/n if n>0 else 0:+.2f}(|{n:.2f}|)'
for l in [1,2,3]:
    for h in range(6):
        A=QK(l,h)
        print(l,h,'tt',stat(T.T@A@T),'tp',stat(T.T@A@PT),'pp',stat(PT.T@A@PT),'pt',stat(PT.T@A@T))
```