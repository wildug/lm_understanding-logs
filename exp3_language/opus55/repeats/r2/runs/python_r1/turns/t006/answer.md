```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def rsv(M,k): u,s,vt=np.linalg.svd(M,full_matrices=False); return vt[:k].T,s[:k],u[:,:k]
P,sP,_=rsv(np.vstack([rd('W_q',0,1),rd('W_k',0,1),rd('W_q',0,5),rd('W_k',0,5)]),16)
print('P sv',' '.join(f'{x:.2f}' for x in sP))
Vd={}
for j in range(6):
    Vt,s,_=rsv(rd('W_v',0,j),4); Vd[j]=Vt
    print(f'L0H{j} V top sv',' '.join(f'{x:.2f}' for x in s),' overlap with P per dir',' '.join(f'{np.linalg.norm(P.T@Vt[:,i])**2:.2f}' for i in range(4)))
for j in range(6):
    Qt,s,_=rsv(rd('W_q',0,j),3); Kt,s2,_=rsv(rd('W_k',0,j),3)
    print(f'L0H{j} Q dirs inP',' '.join(f'{np.linalg.norm(P.T@Qt[:,i])**2:.2f}' for i in range(3)),' K dirs inP',' '.join(f'{np.linalg.norm(P.T@Kt[:,i])**2:.2f}' for i in range(3)))
print('V4 vs V0 cos',np.round(np.linalg.svd(Vd[4][:,:3].T@Vd[0][:,:2],compute_uv=False),2))
```