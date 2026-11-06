```python
import numpy as np
hd=64
w=W['ln1_w.0']
def sub(M,k): 
    U,S,Vt=np.linalg.svd(M); return Vt[:k].T
s2=slice(128,192)
P=np.linalg.svd(np.hstack([sub(W['W_q.0'][s2]*w,24),sub(W['W_k.0'][s2]*w,24)]))[0][:,:24]
OV2=W['W_o.0'][:,s2]@(W['W_v.0'][s2]*w)
V2=sub(OV2,24)
def pc(A,B): return np.round(np.linalg.svd(A.T@B,compute_uv=False),2)
print('P vs V2in',pc(P,V2))
for h in [0,1,3,4,5]:
    s=slice(h*hd,(h+1)*hd)
    O=W['W_o.0'][:,s]@(W['W_v.0'][s]*w)
    vin=sub(O,3)
    print(h,'uniform in vs P',pc(P,vin),'vs V2',pc(V2,vin))
    # also head3 Q K
s3=slice(192,256)
Q3=sub(W['W_q.0'][s3]*w,4);K3=sub(W['W_k.0'][s3]*w,4)
print('H3 q vs P',pc(P,Q3),'k vs P',pc(P,K3),'q vs V2',pc(V2,Q3),'k vs V2',pc(V2,K3))
M=W['W_fc.0']*W['ln2_w.0']
Um=sub(M,30)
print('MLP0 in vs P',pc(P,Um)[:10]); print('MLP0 in vs V2',pc(V2,Um)[:10])
print('MLP0 sv',np.round(np.linalg.svd(M,compute_uv=False)[:40],2))
```