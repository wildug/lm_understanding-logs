```python
import numpy as np
hd=64
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
def QK(l,h):
    s=slice(h*hd,(h+1)*hd); w=W[f'ln1_w.{l}']; return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
def sub(M,k):
    U,S,Vt=np.linalg.svd(M); return Vt[:k].T
def outsub(M,k):
    U,S,Vt=np.linalg.svd(M); return U[:,:k]
def pc(A,B): return np.round(np.linalg.svd(A.T@B,compute_uv=False),2)
O2=OV(0,2)
T=sub(O2,20); O2out=outsub(O2,20)
ev=np.linalg.eigvals(O2); top=ev[np.argsort(-np.abs(ev))[:10]]; print('O2 eig',np.round(top,2))
print('T vs O2out',pc(T,O2out)[:10])
for (l,h) in [(3,0),(3,1),(3,5),(2,2),(1,2)]:
    A=QK(l,h)
    tt=T.T@A@T; ti=T.T@A@O2@T
    def pf(X):
        e=np.linalg.eigvals(X); return round(float(e.real.sum()/np.abs(e).sum()),2), round(float(np.trace(X)),2), round(float(np.linalg.norm(X)),2)
    print(l,h,'tok-tok',pf(tt),'tok-prevtok',pf(ti))
    V=sub(OV(l,h),20); print('   V-in vs T',pc(V,T)[:6],'vs O2out',pc(V,O2out)[:6])
```