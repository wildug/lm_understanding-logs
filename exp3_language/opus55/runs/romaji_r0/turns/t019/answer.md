```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
def QKl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
_,s3,v3=np.linalg.svd(OVl(0,3)); T=v3[:24].T
uq,sq,vk=np.linalg.svd(QKl(0,3)); P=np.linalg.svd(np.hstack([uq[:,:15],vk[:15].T]))[0][:,:20]
levT=(T**2).sum(1); levP=(P**2).sum(1)
print('top T-leverage coords', np.argsort(-levT)[:30], np.sort(levT)[::-1][:30])
print('top P-leverage coords', np.argsort(-levP)[:30], np.sort(levP)[::-1][:30])
w0=W['ln1_w.0']
print('corr ln1_w.0 with levT %.2f levP %.2f'%(np.corrcoef(w0,levT)[0,1],np.corrcoef(w0,levP)[0,1]))
# ln1_w.0 distribution
print(np.histogram(w0,bins=20))
```