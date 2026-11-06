```python
import numpy as np
np.set_printoptions(linewidth=200)
hs=lambda j: slice(64*j,64*j+64)
U,S,Vt=np.linalg.svd(W['W_proj.3'],full_matrices=False)
d=W['ln1_w.3']
def OV(l,j):
    s=hs(j); dd=W[f'ln1_w.{l}']; return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*dd)
def Vread(l,j,k):
    s=hs(j); dd=W[f'ln1_w.{l}']; return np.linalg.svd(W[f'W_v.{l}'][s]*dd)[2][:k].T
B=np.linalg.svd(np.hstack([Vread(0,j,3) for j in [0,1,4,5]]))[0][:,:3]
O=np.linalg.svd(np.hstack([np.linalg.svd(OV(0,j))[0][:,:3] for j in [0,1,4,5]]))[0][:,:3]
T=Vread(0,2,25)
O2=np.linalg.svd(OV(0,2))[0][:,:25]
for j in [5,2,3,4,0]:
    M=OV(3,j); u,s,vt=np.linalg.svd(M)
    for i in range(2):
        out=U.T@u[:,i]; top=np.argsort(-np.abs(out))[:4]
        v=vt[i]; o=np.argsort(-np.abs(v))[:5]
        print(f'L3H{j} sv{i} {s[i]:.1f}: out->proj3 dirs {list(top)} {np.round(out[top],2)} | in coords {list(o)} {np.round(v[o],2)} | in∈B {np.linalg.norm(B.T@v):.2f} O {np.linalg.norm(O.T@v):.2f} T {np.linalg.norm(T.T@v):.2f} prevtokout {np.linalg.norm(O2.T@v):.2f}')
# QK of L3H5: what does it read
s=hs(5); Q=W['W_q.3'][s]*d; K=W['W_k.3'][s]*d; A=Q.T@K
u,sv,vt=np.linalg.svd(A); print('L3H5 QK sv',np.round(sv[:6],2))
for i in range(2):
    print(' q dir coords',list(np.argsort(-np.abs(u[:,i]))[:5]),' k dir coords',list(np.argsort(-np.abs(vt[i]))[:5]), 'k in O',round(float(np.linalg.norm(O.T@vt[i])),2))
```