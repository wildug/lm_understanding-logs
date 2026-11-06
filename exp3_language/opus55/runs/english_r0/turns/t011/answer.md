```python
import numpy as np
hd=64
w0=W['ln1_w.0']
def sub(M,k):
    U,S,Vt=np.linalg.svd(M); return Vt[:k].T
def outsub(M,k):
    U,S,Vt=np.linalg.svd(M); return U[:,:k]
def pc(A,B): return np.round(np.linalg.svd(A.T@B,compute_uv=False),2)
s2=slice(128,192)
P=np.linalg.svd(np.hstack([sub(W['W_q.0'][s2]*w0,24),sub(W['W_k.0'][s2]*w0,24)]))[0][:,:24]
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
Uu=np.linalg.svd(np.hstack([outsub(OV(0,h),2) for h in [0,1,4,5]]))[0][:,:3]
O2=outsub(OV(0,2),24)
T=sub(OV(0,2),24)  # token-ish input subspace
w1=W['ln1_w.1']
for h in range(6):
    s=slice(h*hd,(h+1)*hd)
    Q=W['W_q.1'][s]*w1; K=W['W_k.1'][s]*w1
    A=Q.T@K
    U,S,Vt=np.linalg.svd(A)
    qd=U[:,:3]; kd=Vt[:3].T
    print(h,'S',np.round(S[:5],2))
    for nm,B in [('u',Uu),('P',P),('T',T),('O2',O2)]:
        print('   ',nm,'q',pc(B,qd),'k',pc(B,kd))
    q0=Q@W['ln1_b.1']; k0=K@W['ln1_b.1']
    print('   |q0|',round(float(np.linalg.norm(q0)),2),'|k0|',round(float(np.linalg.norm(k0)),2),'q0.K u',np.round(q0@K@Uu,2),'Q u',np.round(np.linalg.norm(Q@Uu,axis=0),2))
```