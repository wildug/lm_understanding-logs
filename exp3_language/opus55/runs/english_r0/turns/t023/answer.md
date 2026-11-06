```python
import numpy as np
hd=64
w0=W['ln1_w.0']
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
def sub(M,k):
    U,S,Vt=np.linalg.svd(M); return Vt[:k].T
s2=slice(128,192)
P=np.linalg.svd(np.hstack([sub(W['W_q.0'][s2]*w0,24),sub(W['W_k.0'][s2]*w0,24)]))[0][:,:24]
T=sub(OV(0,2),24)
# T orthogonal to P
Tp=T-P@(P.T@T); Tp=np.linalg.svd(Tp)[0][:,:np.sum(np.linalg.svd(Tp,compute_uv=False)>0.5)]
print('Tperp dims',Tp.shape)
Uu=np.linalg.svd(np.hstack([np.linalg.svd(OV(0,h))[0][:,:2] for h in [0,1,4,5]]))[0][:,:3]
O2out=np.linalg.svd(OV(0,2))[0][:,:20]
M0=np.linalg.svd(W['W_proj.0'])[0][:,:60]
for l in range(1,4):
    for h in range(6):
        s=slice(h*hd,(h+1)*hd); w=W[f'ln1_w.{l}']
        K=W[f'W_k.{l}'][s]*w
        q0=W[f'W_q.{l}'][s]@W[f'ln1_b.{l}']
        g=K.T@q0; n=np.linalg.norm(g)
        print(l,h,'|g|',round(float(n),1),' fracs u %.2f P %.2f Tperp %.2f O2 %.2f M0 %.2f'%tuple(np.linalg.norm(B.T@g)**2/n**2 for B in [Uu,P,Tp,O2out,M0]))
```