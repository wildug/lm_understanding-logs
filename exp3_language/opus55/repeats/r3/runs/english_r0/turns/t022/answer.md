```python
import numpy as np
np.set_printoptions(linewidth=200)
hs=lambda j: slice(64*j,64*j+64)
def QK(l,j):
    s=hs(j); d=W[f'ln1_w.{l}']; return (W[f'W_q.{l}'][s]*d).T@(W[f'W_k.{l}'][s]*d)
def OV(l,j):
    s=hs(j); d=W[f'ln1_w.{l}']; return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*d)
def Vread(l,j,k):
    s=hs(j); d=W[f'ln1_w.{l}']; return np.linalg.svd(W[f'W_v.{l}'][s]*d)[2][:k].T
B=np.linalg.svd(np.hstack([Vread(0,j,3) for j in [0,1,4,5]]))[0][:,:3]
O=np.linalg.svd(np.hstack([np.linalg.svd(OV(0,j))[0][:,:3] for j in [0,1,4,5]]))[0][:,:3]
T=Vread(0,2,25)
A02=QK(0,2)
print('0.2 B-block',np.round(B.T@A02@B,2),'eig',np.round(np.linalg.eigvals(B.T@A02@B),2))
for j in [0,1,4,5]:
    M=O.T@OV(0,j)@B; print(f'OV L0H{j} B->O map',np.round(M,2).tolist(),'eig',np.round(np.linalg.eigvals(M),2),'sv',np.round(np.linalg.svd(M,compute_uv=False),2))
    Aj=QK(0,j); print('    QK B-block',np.round(B.T@Aj@B,3).tolist(),' |B^T A|',round(float(np.linalg.norm(B.T@Aj)/np.linalg.norm(Aj)),2),' |A B|',round(float(np.linalg.norm(Aj@B)/np.linalg.norm(Aj)),2))
for l in [1,2]:
    for j in range(6):
        A=QK(l,j); u,s,vt=np.linalg.svd(A@O)
        qd=u[:,:2]
        print(f'L{l}H{j} query partners of key-O: in B {np.linalg.norm(B.T@qd)**2/2:.2f} in O {np.linalg.norm(O.T@qd)**2/2:.2f} in T {np.linalg.norm(T.T@qd)**2/2:.2f}')
```