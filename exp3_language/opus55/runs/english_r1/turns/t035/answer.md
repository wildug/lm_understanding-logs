```python
import numpy as np
def heads(l):
    lw=W[f'ln1_w.{l}']
    Q=W[f'W_q.{l}']*lw[None,:]; K=W[f'W_k.{l}']*lw[None,:]; V=W[f'W_v.{l}']*lw[None,:]
    O=W[f'W_o.{l}']
    return [(Q[64*j:64*j+64],K[64*j:64*j+64],V[64*j:64*j+64],O[:,64*j:64*j+64]) for j in range(6)]
HS=[heads(l) for l in range(4)]
lw0=W['ln1_w.0']
A=np.where(lw0>=0.3)[0]
Q2,K2,V2,O2=HS[0][2]
u,s,vt=np.linalg.svd(np.concatenate([Q2,K2])); P=vt[:24].T
TA=np.eye(384)[:,A]
X=TA-P@(P.T@TA); Uq,Sx,_=np.linalg.svd(X,full_matrices=False); T=Uq[:,:len(A)-24]
print('dim T',T.shape)
s=np.linalg.svd(V2@T,compute_uv=False); print('V2 on T sv',np.round(s[:40],3))
s=np.linalg.svd(V2@P,compute_uv=False); print('V2 on P sv',np.round(s[:24],3))
s=np.linalg.svd(O2@V2@T,compute_uv=False); print('OV2 on T',np.round(s[:40],3))
Bc=np.where(lw0<0.3)[0]; TB=np.eye(384)[:,Bc]
print('O2 output energy in group B coords',np.linalg.norm(TB.T@O2)**2/np.linalg.norm(O2)**2)
for j in range(6):
    O=W['W_o.0'][:,64*j:64*j+64]; print('L0H%d output energy in B'%j, round(float(np.linalg.norm(TB.T@O)**2/np.linalg.norm(O)**2),2))
print('W_proj.0 energy in B',np.linalg.norm(TB.T@W['W_proj.0'])**2/np.linalg.norm(W['W_proj.0'])**2, 'random',len(Bc)/384)
```