```python
import numpy as np
hd=64
def H(l,j):
    lw=W[f'ln1_w.{l}'];s=slice(j*hd,(j+1)*hd)
    Q=W[f'W_q.{l}'][s]*lw; K=W[f'W_k.{l}'][s]*lw; V=W[f'W_v.{l}'][s]*lw; O=W[f'W_o.{l}'][:,s]
    return Q,K,V,O
special=[123,21,51,307,125,35,360,87,273,186]
for j in range(6):
    Q,K,V,O=H(0,j)
    U,S,Vt=np.linalg.svd(O@V)
    for r in range(2):
        u=U[:,r];v=Vt[r]
        print(f'L0H{j} sv{r} {S[r]:.2f} out top dims',np.argsort(-np.abs(u))[:6],np.round(u[np.argsort(-np.abs(u))[:6]],2),' in top dims',np.argsort(-np.abs(v))[:6],np.round(v[np.argsort(-np.abs(v))[:6]],2))
# where do big residual features live: W_o.0 column norms per row dims
for l in range(4):
    on=np.linalg.norm(W[f'W_o.{l}'],axis=1); pn=np.linalg.norm(W[f'W_proj.{l}'],axis=1)
    print(l,'W_o row-norm top',np.argsort(-on)[:8],np.round(np.sort(on)[::-1][:8],2),'median %.2f'%np.median(on),' W_proj top',np.argsort(-pn)[:8],np.round(np.sort(pn)[::-1][:8],2),'median %.2f'%np.median(pn))
```